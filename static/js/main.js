/**
 * SpeechSet client-side utilities:
 * - Mobile sidebar toggle
 * - Loading overlay on heavy POST actions (upload, embeddings, comparison)
 * - Table search & category filtering
 */

document.addEventListener("DOMContentLoaded", () => {
  // Mobile sidebar toggle
  const toggleBtn = document.getElementById("sidebarToggle");
  const sidebar = document.getElementById("ssSidebar");
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }

  // Loading overlay for forms annotated with data-loading-text
  const overlay = document.getElementById("loadingOverlay");
  const overlayText = document.getElementById("loadingOverlayText");
  document.querySelectorAll("form[data-loading-text]").forEach((form) => {
    form.addEventListener("submit", () => {
      if (overlay) {
        if (overlayText) {
          overlayText.textContent = form.getAttribute("data-loading-text") || "Processing...";
        }
        overlay.classList.add("show");
      }
    });
  });

  // Generic table search input binding
  document.querySelectorAll("[data-table-search]").forEach((input) => {
    const tableId = input.getAttribute("data-table-search");
    const table = document.getElementById(tableId);
    if (!table) return;

    const filterFn = () => {
      const query = input.value.trim().toLowerCase();
      const filterSelect = document.querySelector(`[data-table-filter="${tableId}"]`);
      const filterVal = filterSelect ? filterSelect.value.trim().toLowerCase() : "";

      table.querySelectorAll("tbody tr").forEach((row) => {
        const text = row.textContent.toLowerCase();
        const cat = (row.getAttribute("data-filter-value") || "").toLowerCase();
        const matchesQuery = !query || text.includes(query);
        const matchesCat = !filterVal || cat === filterVal;
        row.style.display = matchesQuery && matchesCat ? "" : "none";
      });
    };

    input.addEventListener("input", filterFn);
    const pairedSelect = document.querySelector(`[data-table-filter="${tableId}"]`);
    if (pairedSelect) {
      pairedSelect.addEventListener("change", filterFn);
    }
  });
});

/**
 * Helper to create responsive Chart.js bar/doughnut/scatter charts cleanly.
 */
function renderSpeechSetChart(canvasId, config) {
  const el = document.getElementById(canvasId);
  if (!el || typeof Chart === "undefined") return null;
  return new Chart(el, config);
}
