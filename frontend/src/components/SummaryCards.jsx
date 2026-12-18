export default function SummaryCards({ summary }) {
  const meanConfidence = summary?.confidence_statistics?.mean ?? 0;

  const cards = [
    {
      label: "Total Listings",
      value: summary.total_listings,
      hint: "Marketplace records processed",
    },
    {
      label: "Distinct Products",
      value: summary.distinct_products,
      hint: "Deterministic product groups",
    },
    {
      label: "Duplicate Groups",
      value: summary.duplicate_groups,
      hint: "Groups with 2+ listings",
    },
    {
      label: "Singleton Groups",
      value: summary.singleton_groups,
      hint: "Unique single-listing products",
    },
    {
      label: "Mean Heuristic Confidence",
      value: `${(meanConfidence * 100).toFixed(1)}%`,
      hint: "Pairwise heuristic score (not accuracy)",
    },
    {
      label: "Pipeline Runtime",
      value: `${summary.execution_time_seconds.toFixed(3)}s`,
      hint: "End-to-end Python grouping time",
    },
  ];

  return (
    <section className="summary-section" aria-label="Summary Metrics">
      <div className="summary-grid">
        {cards.map((card) => (
          <article key={card.label} className="summary-card">
            <span className="summary-label">{card.label}</span>
            <strong className="summary-value">{card.value}</strong>
            <span className="summary-hint">{card.hint}</span>
          </article>
        ))}
      </div>
      <p className="confidence-disclaimer">
        <strong>Note:</strong> Confidence indicators reflect heuristic pairwise
        similarity/separation scores from the matching pipeline, not verified
        ground-truth accuracy.
      </p>
    </section>
  );
}
