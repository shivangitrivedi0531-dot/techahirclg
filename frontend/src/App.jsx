import { useEffect, useMemo, useState } from "react";
import FilterBar from "./components/FilterBar.jsx";
import GroupCard from "./components/GroupCard.jsx";
import SummaryCards from "./components/SummaryCards.jsx";

export default function App() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const [search, setSearch] = useState("");
  const [brand, setBrand] = useState("");
  const [category, setCategory] = useState("");
  const [duplicatesOnly, setDuplicatesOnly] = useState(true);
  const [expandedIds, setExpandedIds] = useState(() => new Set());

  useEffect(() => {
    let active = true;
    fetch("/data/dashboard.json")
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to load dashboard.json (HTTP ${res.status})`);
        }
        return res.json();
      })
      .then((json) => {
        if (!active) return;
        setData(json);
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setError(err.message || "Unable to load dashboard data.");
        setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const filteredGroups = useMemo(() => {
    if (!data?.groups) return [];
    const query = search.trim().toLowerCase();

    return data.groups.filter((group) => {
      if (duplicatesOnly && !group.is_duplicate) return false;
      if (brand && group.brand !== brand) return false;
      if (category && group.category !== category) return false;
      if (!query) return true;

      if (group.group_id.toLowerCase().includes(query)) return true;
      if (group.representative_title.toLowerCase().includes(query)) return true;
      return group.listings.some(
        (item) =>
          item.id.toLowerCase().includes(query) ||
          item.title.toLowerCase().includes(query) ||
          item.seller.toLowerCase().includes(query) ||
          item.details.toLowerCase().includes(query)
      );
    });
  }, [data, search, brand, category, duplicatesOnly]);

  const toggleGroup = (groupId) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  };

  const handleExpandAll = () => {
    setExpandedIds(new Set(filteredGroups.map((g) => g.group_id)));
  };

  const handleCollapseAll = () => {
    setExpandedIds(new Set());
  };

  const handleDownloadCsv = async () => {
    try {
      const res = await fetch("/data/groups.csv");
      if (!res.ok) throw new Error("groups.csv fetch failed");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "groups.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch {
      if (!data?.groups) return;
      const rows = ["id,group_id"];
      const listingRows = [];
      for (const group of data.groups) {
        for (const item of group.listings) {
          listingRows.push({ id: item.id, group_id: group.group_id });
        }
      }
      listingRows.sort((a, b) => a.id.localeCompare(b.id));
      for (const row of listingRows) {
        rows.push(`${row.id},${row.group_id}`);
      }
      const blob = new Blob([rows.join("\n") + "\n"], {
        type: "text/csv;charset=utf-8;",
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "groups.csv";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    }
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">Entity Resolution Explorer</p>
          <h1>Duplicate Listing Finder</h1>
        </div>
        <p className="subtitle">
          Inspect Python-grouped marketplace listings, seller price spreads, and
          heuristic group confidence scores.
        </p>
      </header>

      <main className="app-main">
        {loading && (
          <div className="status-box">Loading Python pipeline results...</div>
        )}

        {error && (
          <div className="status-box status-error">
            <strong>Error:</strong> {error}. Run <code>python main.py</code> to
            generate <code>frontend/public/data/dashboard.json</code>.
          </div>
        )}

        {!loading && !error && data && (
          <>
            <SummaryCards summary={data.summary} />

            <FilterBar
              search={search}
              onSearchChange={setSearch}
              brand={brand}
              onBrandChange={setBrand}
              category={category}
              onCategoryChange={setCategory}
              duplicatesOnly={duplicatesOnly}
              onDuplicatesOnlyChange={setDuplicatesOnly}
              brands={data.filters.brands}
              categories={data.filters.categories}
              visibleCount={filteredGroups.length}
              totalCount={data.groups.length}
              onExpandAll={handleExpandAll}
              onCollapseAll={handleCollapseAll}
              onDownloadCsv={handleDownloadCsv}
            />

            <section className="groups-list" aria-label="Product Groups">
              {filteredGroups.length === 0 ? (
                <div className="status-box">
                  No groups match the current filters.
                </div>
              ) : (
                filteredGroups.map((group) => (
                  <GroupCard
                    key={group.group_id}
                    group={group}
                    expanded={expandedIds.has(group.group_id)}
                    onToggle={toggleGroup}
                  />
                ))
              )}
            </section>
          </>
        )}
      </main>
    </div>
  );
}
