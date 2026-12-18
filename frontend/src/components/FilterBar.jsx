export default function FilterBar({
  search,
  onSearchChange,
  brand,
  onBrandChange,
  category,
  onCategoryChange,
  duplicatesOnly,
  onDuplicatesOnlyChange,
  brands,
  categories,
  visibleCount,
  totalCount,
  onExpandAll,
  onCollapseAll,
  onDownloadCsv,
}) {
  return (
    <section className="controls-panel" aria-label="Filter Controls">
      <div className="controls-row">
        <div className="control-group control-search">
          <label htmlFor="search-input">Search groups or listings</label>
          <input
            id="search-input"
            type="search"
            value={search}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search by group ID, listing ID, title, or seller..."
          />
        </div>

        <div className="control-group">
          <label htmlFor="brand-select">Brand</label>
          <select
            id="brand-select"
            value={brand}
            onChange={(e) => onBrandChange(e.target.value)}
          >
            <option value="">All Brands</option>
            {brands.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="category-select">Category</label>
          <select
            id="category-select"
            value={category}
            onChange={(e) => onCategoryChange(e.target.value)}
          >
            <option value="">All Categories</option>
            {categories.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="controls-footer">
        <div className="controls-left">
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={duplicatesOnly}
              onChange={(e) => onDuplicatesOnlyChange(e.target.checked)}
            />
            <span>Duplicate groups only (2+ listings)</span>
          </label>
          <span className="results-count">
            Showing <strong>{visibleCount}</strong> of{" "}
            <strong>{totalCount}</strong> groups
          </span>
        </div>

        <div className="controls-actions">
          <button type="button" className="btn btn-secondary" onClick={onExpandAll}>
            Expand Visible
          </button>
          <button type="button" className="btn btn-secondary" onClick={onCollapseAll}>
            Collapse All
          </button>
          <button type="button" className="btn btn-primary" onClick={onDownloadCsv}>
            Download groups.csv
          </button>
        </div>
      </div>
    </section>
  );
}
