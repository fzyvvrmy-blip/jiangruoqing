"""Rebuild the two matched-flight figures for slides 11 and 12 from data/clean."""
from pathlib import Path
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
out = root / "output" / "figures"
out.mkdir(exist_ok=True, parents=True)
db = duckdb.connect()
files = [str(root / "data" / "clean" / f"flights_2024_{m:02}.parquet") for m in range(1, 11)]
db.read_parquet(files).create_view("flights")
# Keep the original EDA development sample and match within marketing carrier.
db.execute("""
CREATE TEMP TABLE matched AS
SELECT FlightDate, Origin, Dest, Marketing_Airline_Network, LCC,
       avg(100.0 * ArrDel15) FILTER (ScheduledHour BETWEEN 6 AND 8) AS morning,
       avg(100.0 * ArrDel15) FILTER (ScheduledHour BETWEEN 18 AND 20) AS evening
FROM flights WHERE HasArrival AND HHILag1 IS NOT NULL
GROUP BY ALL HAVING morning IS NOT NULL AND evening IS NOT NULL
""")
n, am, pm = db.execute("SELECT count(*),avg(morning),avg(evening) FROM matched").fetchone()
print("Matched carrier-route-days, morning %, evening %, gap (pp):", n, am, pm, pm-am)


def shared(exclude_wn=False):
    """Average carriers within type, then weight shared directional route-days equally."""
    rows = db.execute("""
    WITH by_type AS (
        SELECT FlightDate, Origin, Dest, LCC, avg(morning) AS m, avg(evening) AS e
        FROM matched WHERE NOT (? AND Marketing_Airline_Network = 'WN')
        GROUP BY ALL
    ), common AS (
        SELECT * FROM by_type QUALIFY count(*) OVER (PARTITION BY FlightDate, Origin, Dest) = 2
    )
    SELECT LCC, count(*), avg(m), avg(e) FROM common GROUP BY LCC ORDER BY LCC
    """, [exclude_wn]).fetchall()
    network, low = rows
    diff = (low[3]-low[2]) - (network[3]-network[2])
    print("Without WN" if exclude_wn else "All carriers", rows, "gap difference (pp)", diff)
    return rows


rates = shared()
shared(True)
print("Late aircraft share (%) among delays with attribution:", db.execute("""
SELECT ScheduledHour < 12 AS is_morning, avg(100.0 * (LateAircraftDelay > 0)::int)
FROM flights WHERE HasArrival AND HHILag1 IS NOT NULL AND ArrDel15 = 1
AND LateAircraftDelay IS NOT NULL AND (ScheduledHour BETWEEN 6 AND 8 OR ScheduledHour BETWEEN 18 AND 20)
GROUP BY ALL ORDER BY 1 DESC
""").fetchall())

navy, blue = "#193F6B", "#126BCC"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "DejaVu Sans"],
                     "font.size": 18, "text.color": navy, "xtick.color": navy, "ytick.color": navy})


def axes():
    fig, ax = plt.subplots(figsize=(8.4, 4.1), dpi=220)
    fig.subplots_adjust(left=.115, bottom=.19, right=.98, top=.94)
    ax.set_ylim(0, 42)
    ax.set_yticks(range(0, 41, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#CDDEEF", lw=1)
    return fig, ax


fig, ax = axes()
ax.set_xlim(-.55, 1.55)
ax.bar([0, 1], [am, pm], width=.54, color=["#80B6EB", blue])
ax.set_xticks([0, 1], ["Morning  06:00–08:59", "Evening  18:00–20:59"])
for i, val in enumerate((am, pm)):
    ax.text(i, val+1, f"{val:.2f}%", ha="center", weight="bold", fontsize=23)
fig.savefig(out / "matched_11_delay.png", transparent=True)
plt.close(fig)

fig, ax = axes()
ax.set_xlim(-.30, 1.53)
ax.set_xticks([0, 1], ["Morning", "Evening"])
for lcc, count, start, end in rates:
    color = blue if lcc else navy
    name = "Low-cost" if lcc else "Network"
    ax.plot([0, 1], [start, end], color=color, lw=4, marker="o", ms=11 if lcc else 9)
    ax.text(-.03, start+(-2 if lcc else 2), f"{start:.2f}%", ha="right", va="center",
            color=color, weight="bold")
    ax.text(1.04, end, f"{name}\n{end:.2f}%", va="center", color=color, weight="bold")
    ax.text(.53, start+.53*(end-start)+(5 if lcc else -5), f"+{end-start:.2f} pp",
            ha="center", va="center", weight="bold", color=color, fontsize=19)
fig.savefig(out / "matched_12_carriers.png", transparent=True)
plt.close(fig)

