"""
SpeechSet: Multilingual Speech Training-Set Selection and Data Valuation Platform.
Main Flask web application entry point.
"""
import csv
import io
import os
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional

from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from config import Config
from modules.audio_quality import QUALITY_SCORING_RUBRIC
from modules.database import DatabaseManager
from modules.dataset_manager import DatasetManager
from modules.dataset_valuation import compare_all_methods, compute_dataset_overview
from modules.diversity_analysis import (
    compute_cosine_similarity_matrix,
    compute_pca_projection,
    summarize_embedding_diversity,
)
from modules.report_generator import (
    export_comparison_report_csv,
    export_dataset_analysis_csv,
    export_quality_report_csv,
    export_selected_audio_zip,
    export_selected_metadata_csv,
    generate_summary_report,
)
from modules.sample_selection import SELECTION_METHODS, run_selection_method
from modules.speech_embeddings import (
    extract_dataset_embeddings,
    get_xlsr_environment_status,
    load_dataset_embeddings,
)


def create_app(db_path: Optional[str] = None) -> Flask:
    """Application factory for SpeechSet."""
    Config.ensure_directories()
    app = Flask(__name__)
    app.config.from_object(Config)

    db = DatabaseManager(db_path=db_path)
    dataset_manager = DatasetManager(db=db)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def get_active_dataset() -> Optional[Dict[str, Any]]:
        datasets = db.list_datasets()
        if not datasets:
            session.pop("active_dataset_id", None)
            return None

        req_id = request.args.get("dataset_id", type=int)
        if req_id:
            ds = db.get_dataset(req_id)
            if ds:
                session["active_dataset_id"] = ds["id"]
                return ds

        sess_id = session.get("active_dataset_id")
        if sess_id:
            ds = db.get_dataset(int(sess_id))
            if ds:
                return ds

        session["active_dataset_id"] = datasets[0]["id"]
        return datasets[0]

    @app.context_processor
    def inject_globals():
        datasets = db.list_datasets()
        active_id = session.get("active_dataset_id")
        active_ds = db.get_dataset(int(active_id)) if active_id else (datasets[0] if datasets else None)
        return {
            "all_datasets": datasets,
            "active_dataset": active_ds,
            "supported_languages": Config.SUPPORTED_LANGUAGES,
            "supported_extensions": sorted(Config.SUPPORTED_AUDIO_EXTENSIONS),
        }

    # ------------------------------------------------------------------
    # Dataset Switching & Deletion
    # ------------------------------------------------------------------
    @app.route("/set-dataset/<int:dataset_id>", methods=["POST", "GET"])
    def set_dataset(dataset_id: int):
        ds = db.get_dataset(dataset_id)
        if ds:
            session["active_dataset_id"] = ds["id"]
            flash(f"Switched active dataset to '{ds['name']}'.", "info")
        else:
            flash("Selected dataset was not found.", "warning")
        next_url = request.args.get("next") or request.referrer or url_for("index")
        return redirect(next_url)

    @app.route("/delete-dataset/<int:dataset_id>", methods=["POST"])
    def delete_dataset(dataset_id: int):
        ds = db.get_dataset(dataset_id)
        if ds:
            db.delete_dataset(dataset_id)
            if session.get("active_dataset_id") == dataset_id:
                session.pop("active_dataset_id", None)
            flash(f"Deleted dataset '{ds['name']}'.", "success")
        else:
            flash("Dataset not found.", "warning")
        return redirect(url_for("upload_page"))

    # ------------------------------------------------------------------
    # Page 1: Home / Dashboard
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        ds = get_active_dataset()
        overview = None
        latest_runs = {}
        recent_history = []
        pipeline_status = {}

        if ds:
            records = db.get_audio_files(ds["id"])
            overview = compute_dataset_overview(records)
            latest_runs = db.get_latest_selection_by_method(ds["id"])
            recent_history = db.get_history(ds["id"], limit=8)
            pipeline_status = {
                "uploaded": overview["total_samples"] > 0,
                "preprocessed": overview["valid_samples"] > 0,
                "quality_scored": any(r["quality_category"] != "Pending" for r in records),
                "embeddings_ready": bool(ds.get("embeddings_model")),
                "selection_run": len(latest_runs) > 0,
            }

        return render_template(
            "index.html",
            dataset=ds,
            overview=overview,
            latest_runs=latest_runs,
            recent_history=recent_history,
            pipeline_status=pipeline_status,
        )

    # ------------------------------------------------------------------
    # Page 2: Dataset Upload
    # ------------------------------------------------------------------
    @app.route("/upload", methods=["GET", "POST"])
    def upload_page():
        if request.method == "POST":
            action = request.form.get("action", "upload_audio")

            if action == "update_metadata":
                target_id = request.form.get("dataset_id", type=int)
                csv_file = request.files.get("metadata_csv")
                if not target_id or not csv_file or not csv_file.filename:
                    flash("Please select a dataset and a valid metadata CSV file.", "danger")
                    return redirect(url_for("upload_page"))

                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    csv_file.save(tmp.name)
                    tmp_path = tmp.name
                try:
                    res = dataset_manager.apply_metadata_csv_to_dataset(target_id, tmp_path)
                    session["active_dataset_id"] = target_id
                    for w in res.get("warnings", []):
                        flash(w, "warning")
                    flash(
                        f"Updated metadata and re-scored quality for {res['updated_count']} recordings.",
                        "success",
                    )
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                return redirect(url_for("overview_page"))

            # Standard upload flow
            mode = request.form.get("dataset_mode", "new")
            dataset_name = (request.form.get("dataset_name") or "").strip()
            dataset_desc = (request.form.get("dataset_description") or "").strip()
            existing_id = request.form.get("existing_dataset_id", type=int)
            normalize_audio = request.form.get("normalize_audio", "on") == "on"

            audio_files = request.files.getlist("audio_files")
            metadata_csv = request.files.get("metadata_csv")

            valid_uploads = [f for f in audio_files if f and f.filename]
            if not valid_uploads:
                flash("Please select at least one audio file to upload.", "danger")
                return redirect(url_for("upload_page"))

            if mode == "existing" and existing_id:
                ds = db.get_dataset(existing_id)
                if not ds:
                    flash("Selected existing dataset not found.", "danger")
                    return redirect(url_for("upload_page"))
                target_dataset_id = ds["id"]
            else:
                if not dataset_name:
                    dataset_name = f"Multilingual Speech Dataset ({len(valid_uploads)} files)"
                target_dataset_id = db.create_dataset(dataset_name, dataset_desc)

            try:
                result = dataset_manager.ingest_files(
                    dataset_id=target_dataset_id,
                    uploaded_audio_files=valid_uploads,
                    metadata_csv_file=metadata_csv,
                    normalize_audio=normalize_audio,
                )
                session["active_dataset_id"] = target_dataset_id
                for w in result.get("warnings", []):
                    flash(w, "warning")
                stats = result["stats"]
                flash(
                    f"Uploaded {result['ingested_count']} files: "
                    f"{stats['valid_files']} valid, {stats['invalid_files']} invalid, "
                    f"{stats['duplicate_files']} duplicates, "
                    f"{stats['missing_metadata_files']} missing/incomplete metadata.",
                    "success",
                )
                return redirect(url_for("overview_page"))
            except Exception as exc:
                flash(f"Upload processing failed: {exc}", "danger")
                return redirect(url_for("upload_page"))

        ds = get_active_dataset()
        files = db.get_audio_files(ds["id"]) if ds else []
        return render_template("upload.html", dataset=ds, files=files)

    @app.route("/download-metadata-template")
    def download_metadata_template():
        """Serve a clean CSV template illustrating required metadata columns."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["filename", "speaker_id", "language", "transcript"])
        writer.writerow(["sample_telugu_01.wav", "SPK_TE_01", "Telugu", "నమస్కారం"])
        writer.writerow(["sample_english_01.wav", "SPK_EN_01", "English", "Hello world"])
        writer.writerow(["sample_tamil_01.flac", "SPK_TA_01", "Tamil", "வணக்கம்"])
        writer.writerow(["sample_hindi_01.mp3", "SPK_HI_01", "Hindi", "नमस्ते"])
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=speechset_metadata_template.csv"},
        )

    # ------------------------------------------------------------------
    # Page 3: Dataset Overview & Extracted Features
    # ------------------------------------------------------------------
    @app.route("/overview")
    def overview_page():
        ds = get_active_dataset()
        records = db.get_audio_files(ds["id"]) if ds else []
        overview = compute_dataset_overview(records) if ds else None

        # Duration histogram bins for chart
        duration_bins = {"0–1s": 0, "1–2s": 0, "2–5s": 0, "5–10s": 0, ">10s": 0}
        for r in records:
            if not r["is_valid"]:
                continue
            d = r["duration_sec"]
            if d < 1.0:
                duration_bins["0–1s"] += 1
            elif d < 2.0:
                duration_bins["1–2s"] += 1
            elif d < 5.0:
                duration_bins["2–5s"] += 1
            elif d < 10.0:
                duration_bins["5–10s"] += 1
            else:
                duration_bins[">10s"] += 1

        return render_template(
            "overview.html",
            dataset=ds,
            overview=overview,
            records=records,
            duration_bins=duration_bins,
        )

    @app.route("/audio/<int:file_id>")
    def serve_audio_file(file_id: int):
        """Stream an uploaded audio file for in-browser playback."""
        rec = db.get_audio_file_by_id(file_id)
        if not rec or not rec["is_valid"]:
            return ("Audio not available", 404)
        path = rec["processed_path"] if (rec.get("processed_path") and os.path.exists(rec["processed_path"])) else rec["file_path"]
        if not path or not os.path.exists(path):
            return ("File missing on disk", 404)
        return send_file(path)

    # ------------------------------------------------------------------
    # Page 4: Audio Quality Analysis
    # ------------------------------------------------------------------
    @app.route("/quality")
    @app.route("/analysis")
    def quality_page():
        ds = get_active_dataset()
        records = db.get_audio_files(ds["id"]) if ds else []
        overview = compute_dataset_overview(records) if ds else None

        # Score histogram buckets (0-20, 20-40, 40-60, 60-80, 80-100)
        score_bins = {"0–20": 0, "20–40": 0, "40–60": 0, "60–80": 0, "80–100": 0}
        issue_counter: Counter = Counter()
        for r in records:
            s = float(r.get("quality_score", 0.0))
            if s < 20:
                score_bins["0–20"] += 1
            elif s < 40:
                score_bins["20–40"] += 1
            elif s < 60:
                score_bins["40–60"] += 1
            elif s < 80:
                score_bins["60–80"] += 1
            else:
                score_bins["80–100"] += 1
            for iss in r.get("quality_issues", []):
                # Group parameterized issues by prefix before '('
                label = iss.split("(")[0].strip()
                issue_counter[label] += 1

        return render_template(
            "quality.html",
            dataset=ds,
            overview=overview,
            records=records,
            score_bins=score_bins,
            issue_counts=dict(issue_counter),
            rubric=QUALITY_SCORING_RUBRIC,
        )

    # ------------------------------------------------------------------
    # Page 5: Speech Embeddings (Wav2Vec2 XLS-R)
    # ------------------------------------------------------------------
    @app.route("/embeddings", methods=["GET", "POST"])
    def embeddings_page():
        ds = get_active_dataset()
        env_status = get_xlsr_environment_status()

        if request.method == "POST":
            if not ds:
                flash("Please upload a dataset before extracting embeddings.", "warning")
                return redirect(url_for("upload_page"))

            model_name = (request.form.get("model_name") or Config.DEFAULT_XLSR_MODEL).strip()
            max_sec = request.form.get("max_duration_sec", type=float) or Config.DEFAULT_MAX_AUDIO_SECONDS_FOR_EMBEDDING
            try:
                res = extract_dataset_embeddings(
                    dataset_id=ds["id"],
                    db=db,
                    model_name=model_name,
                    max_duration_sec=max_sec,
                )
                if res["success"]:
                    flash(
                        f"Extracted {res['extracted_count']} embeddings (dim={res['embedding_dim']}) "
                        f"using {res['model_name']} on {res['device']}.",
                        "success",
                    )
                else:
                    flash(res.get("error", "Embedding extraction failed."), "danger")
            except Exception as exc:
                flash(f"Embedding extraction error: {exc}", "danger")
            return redirect(url_for("embeddings_page"))

        records = db.get_audio_files(ds["id"]) if ds else []
        diversity_summary = None
        pca_points: List[Dict[str, Any]] = []
        similarity_preview: List[Dict[str, Any]] = []

        if ds:
            emb_matrix, id_to_row = load_dataset_embeddings(ds["id"], db=db)
            if emb_matrix is not None and len(id_to_row) > 0:
                diversity_summary = summarize_embedding_diversity(emb_matrix)
                pca_points = compute_pca_projection(emb_matrix, records, id_to_row)

                # Top similarity pairs (up to 10 sample pairs for inspection)
                if emb_matrix.shape[0] >= 2:
                    sim_mat = compute_cosine_similarity_matrix(emb_matrix)
                    row_to_rec = {
                        id_to_row[r["id"]]: r for r in records if r["id"] in id_to_row
                    }
                    pairs = []
                    n_emb = emb_matrix.shape[0]
                    limit_n = min(n_emb, 25)
                    for i in range(limit_n):
                        for j in range(i + 1, limit_n):
                            s_val = float(sim_mat[i, j])
                            pairs.append(
                                {
                                    "file_a": row_to_rec[i]["original_filename"],
                                    "lang_a": row_to_rec[i]["language"],
                                    "file_b": row_to_rec[j]["original_filename"],
                                    "lang_b": row_to_rec[j]["language"],
                                    "cosine_similarity": round(s_val, 4),
                                    "cosine_distance": round(1.0 - s_val, 4),
                                }
                            )
                    pairs.sort(key=lambda p: p["cosine_distance"], reverse=True)
                    similarity_preview = pairs[:12]

        return render_template(
            "embeddings.html",
            dataset=ds,
            env_status=env_status,
            records=records,
            diversity_summary=diversity_summary,
            pca_points=pca_points,
            similarity_preview=similarity_preview,
        )

    # ------------------------------------------------------------------
    # Page 6: Intelligent Sample Selection
    # ------------------------------------------------------------------
    @app.route("/selection", methods=["GET", "POST"])
    def selection_page():
        ds = get_active_dataset()
        selection_result = None
        selected_vs_unselected = None

        if request.method == "POST":
            if not ds:
                flash("Please upload a dataset first.", "warning")
                return redirect(url_for("upload_page"))

            method = request.form.get("method", "random")
            target_count = request.form.get("target_count", type=int) or 5
            seed = request.form.get("seed", type=int)
            if seed is None:
                seed = Config.DEFAULT_RANDOM_SEED
            min_quality = request.form.get("min_quality", type=float)
            if min_quality is None:
                min_quality = Config.DEFAULT_QUALITY_SELECTION_THRESHOLD
            max_per_speaker = request.form.get("max_per_speaker", type=int)
            exclude_duplicates = request.form.get("exclude_duplicates", "on") == "on"

            try:
                selection_result = run_selection_method(
                    dataset_id=ds["id"],
                    method=method,
                    target_count=target_count,
                    db=db,
                    seed=seed,
                    min_quality=min_quality,
                    max_per_speaker=max_per_speaker,
                    exclude_duplicates=exclude_duplicates,
                    save_run=True,
                )
                if selection_result.get("warning"):
                    flash(selection_result["warning"], "warning")
                else:
                    m = selection_result["metrics"]
                    flash(
                        f"{selection_result['method_label']} completed: selected "
                        f"{m['selected_samples']} samples ({m['selection_ratio_pct']}%), "
                        f"Speaker Coverage {m['speaker_coverage_pct']}%.",
                        "success",
                    )
            except Exception as exc:
                flash(f"Selection error: {exc}", "danger")

        records = db.get_audio_files(ds["id"]) if ds else []
        runs = db.get_selection_runs(ds["id"]) if ds else []

        # If GET and there is a saved run, show the latest run by default
        if selection_result is None and runs:
            latest = runs[0]
            selected_set = set(latest["selected_ids"])
            selected_recs = [r for r in records if r["id"] in selected_set]
            selection_result = {
                "run_id": latest["id"],
                "dataset_id": ds["id"],
                "method": latest["method"],
                "method_label": SELECTION_METHODS.get(latest["method"], {}).get("label", latest["method"]),
                "strategy": SELECTION_METHODS.get(latest["method"], {}).get("strategy", ""),
                "target_count": latest["target_count"],
                "parameters": latest["parameters"],
                "selected_ids": latest["selected_ids"],
                "selected_records": selected_recs,
                "metrics": latest["metrics"],
            }

        if selection_result and records:
            sel_ids = set(selection_result["selected_ids"])
            sel_recs = [r for r in records if r["id"] in sel_ids and r["is_valid"]]
            unsel_recs = [r for r in records if r["id"] not in sel_ids and r["is_valid"]]
            selected_vs_unselected = {
                "selected_count": len(sel_recs),
                "unselected_count": len(unsel_recs),
                "selected_avg_quality": round(
                    sum(r["quality_score"] for r in sel_recs) / len(sel_recs), 2
                )
                if sel_recs
                else 0.0,
                "unselected_avg_quality": round(
                    sum(r["quality_score"] for r in unsel_recs) / len(unsel_recs), 2
                )
                if unsel_recs
                else 0.0,
                "selected_avg_duration": round(
                    sum(r["duration_sec"] for r in sel_recs) / len(sel_recs), 2
                )
                if sel_recs
                else 0.0,
                "unselected_avg_duration": round(
                    sum(r["duration_sec"] for r in unsel_recs) / len(unsel_recs), 2
                )
                if unsel_recs
                else 0.0,
            }

        return render_template(
            "selection.html",
            dataset=ds,
            records=records,
            methods=SELECTION_METHODS,
            selection_result=selection_result,
            selected_vs_unselected=selected_vs_unselected,
            recent_runs=runs[:10],
        )

    # ------------------------------------------------------------------
    # Page 7: Dataset Valuation & Comparison
    # ------------------------------------------------------------------
    @app.route("/comparison", methods=["GET", "POST"])
    def comparison_page():
        ds = get_active_dataset()
        comparison_errors: Dict[str, str] = {}

        if request.method == "POST":
            if not ds:
                flash("Please upload a dataset first.", "warning")
                return redirect(url_for("upload_page"))
            target_count = request.form.get("target_count", type=int) or 5
            seed = request.form.get("seed", type=int)
            if seed is None:
                seed = Config.DEFAULT_RANDOM_SEED
            min_quality = request.form.get("min_quality", type=float)
            if min_quality is None:
                min_quality = Config.DEFAULT_QUALITY_SELECTION_THRESHOLD
            exclude_duplicates = request.form.get("exclude_duplicates", "on") == "on"

            res = compare_all_methods(
                dataset_id=ds["id"],
                target_count=target_count,
                db=db,
                seed=seed,
                min_quality=min_quality,
                exclude_duplicates=exclude_duplicates,
            )
            comparison_errors = res.get("errors", {})
            if res["comparisons"]:
                flash(
                    f"Compared {len(res['comparisons'])} selection methods for target N={target_count}.",
                    "success",
                )
            for method_key, err_msg in comparison_errors.items():
                flash(f"{SELECTION_METHODS[method_key]['label']}: {err_msg}", "warning")

        records = db.get_audio_files(ds["id"]) if ds else []
        overview = compute_dataset_overview(records) if ds else None
        latest_by_method = db.get_latest_selection_by_method(ds["id"]) if ds else {}

        ordered_comparisons = []
        for method in ["random", "balanced_speaker", "quality", "diversity"]:
            if method in latest_by_method:
                run = latest_by_method[method]
                ordered_comparisons.append({"run": run, **run["metrics"]})

        return render_template(
            "comparison.html",
            dataset=ds,
            overview=overview,
            comparisons=ordered_comparisons,
            comparison_errors=comparison_errors,
        )

    # ------------------------------------------------------------------
    # Page 8: Reports & Downloads
    # ------------------------------------------------------------------
    @app.route("/reports")
    def reports_page():
        ds = get_active_dataset()
        runs = db.get_selection_runs(ds["id"]) if ds else []
        history = db.get_history(ds["id"], limit=30) if ds else []
        summary_data = generate_summary_report(ds["id"], db=db) if ds else None
        return render_template(
            "reports.html",
            dataset=ds,
            runs=runs,
            history=history,
            summary_data=summary_data,
        )

    @app.route("/export/<report_type>")
    def export_report(report_type: str):
        ds = get_active_dataset()
        if not ds:
            flash("No active dataset available for export.", "warning")
            return redirect(url_for("reports_page"))

        run_id = request.args.get("run_id", type=int)
        use_processed = request.args.get("processed", default="0") == "1"
        try:
            if report_type == "dataset_csv":
                path = export_dataset_analysis_csv(ds["id"], db=db)
            elif report_type == "quality_csv":
                path = export_quality_report_csv(ds["id"], db=db)
            elif report_type == "selected_csv":
                path = export_selected_metadata_csv(ds["id"], run_id=run_id, db=db)
            elif report_type == "comparison_csv":
                path = export_comparison_report_csv(ds["id"], db=db)
            elif report_type == "selected_zip":
                path = export_selected_audio_zip(
                    ds["id"], run_id=run_id, use_processed=use_processed, db=db
                )
            elif report_type == "summary_md":
                summary = generate_summary_report(ds["id"], db=db)
                path = summary["report_path"]
            else:
                flash(f"Unknown report type '{report_type}'.", "danger")
                return redirect(url_for("reports_page"))

            db.log_history(ds["id"], "REPORT_EXPORTED", f"Exported {report_type}: {os.path.basename(path)}")
            return send_file(path, as_attachment=True)
        except Exception as exc:
            flash(f"Export failed: {exc}", "danger")
            return redirect(url_for("reports_page"))

    # ------------------------------------------------------------------
    # Page 9: About Project
    # ------------------------------------------------------------------
    @app.route("/about")
    def about_page():
        return render_template("about.html", rubric=QUALITY_SCORING_RUBRIC)

    # ------------------------------------------------------------------
    # JSON Health / API endpoints
    # ------------------------------------------------------------------
    @app.route("/api/health")
    def api_health():
        return jsonify({"status": "ok", "app": "SpeechSet", "xlsr": get_xlsr_environment_status()})

    return app


if __name__ == "__main__":
    application = create_app()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    application.run(host="127.0.0.1", port=port, debug=debug)
