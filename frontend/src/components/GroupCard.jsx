function getConfidenceTier(score) {
  if (score >= 0.85) return { label: "High", className: "badge-high" };
  if (score >= 0.70) return { label: "Medium", className: "badge-medium" };
  return { label: "Review", className: "badge-low" };
}

function formatInr(amount) {
  return `₹${Number(amount).toLocaleString("en-IN")}`;
}

export default function GroupCard({ group, expanded, onToggle }) {
  const tier = getConfidenceTier(group.heuristic_confidence);
  const pct = Math.round(group.heuristic_confidence * 100);
  const sortedListings = [...group.listings].sort((a, b) => a.price - b.price);
  const priceLabel =
    group.min_price === group.max_price
      ? formatInr(group.min_price)
      : `${formatInr(group.min_price)} – ${formatInr(group.max_price)}`;

  return (
    <article className={`group-card ${expanded ? "is-expanded" : ""}`}>
      <button
        type="button"
        className="group-header"
        onClick={() => onToggle(group.group_id)}
        aria-expanded={expanded}
      >
        <div className="group-main">
          <div className="group-badges">
            <span className="group-id">{group.group_id}</span>
            <span className="pill">{group.category}</span>
            <span className="pill pill-muted">{group.brand}</span>
            <span className={`pill ${group.is_duplicate ? "pill-dup" : "pill-single"}`}>
              {group.size} {group.size === 1 ? "listing" : "listings"}
            </span>
          </div>
          <h2 className="group-title">{group.representative_title}</h2>
        </div>

        <div className="group-meta">
          <div className="price-range">
            <span className="meta-caption">Price Range</span>
            <strong>{priceLabel}</strong>
          </div>

          <div
            className="confidence-box"
            title="Heuristic confidence score (not verified accuracy)"
          >
            <span className="meta-caption">Heuristic Confidence</span>
            <div className="confidence-row">
              <span className={`confidence-badge ${tier.className}`}>
                {pct}% · {tier.label}
              </span>
            </div>
            <div className="confidence-bar" aria-hidden="true">
              <div
                className={`confidence-fill ${tier.className}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>

          <span className="chevron" aria-hidden="true">
            {expanded ? "▲" : "▼"}
          </span>
        </div>
      </button>

      {expanded && (
        <div className="group-body">
          <div className="table-wrap">
            <table className="listings-table">
              <thead>
                <tr>
                  <th>Listing ID</th>
                  <th>Original Title</th>
                  <th>Details</th>
                  <th>Seller</th>
                  <th className="col-price">Price</th>
                </tr>
              </thead>
              <tbody>
                {sortedListings.map((item) => (
                  <tr key={item.id}>
                    <td className="mono">{item.id}</td>
                    <td>{item.title}</td>
                    <td className="details-cell">
                      {item.details ? item.details : <span className="muted">—</span>}
                    </td>
                    <td>{item.seller}</td>
                    <td className="col-price mono">{formatInr(item.price)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </article>
  );
}
