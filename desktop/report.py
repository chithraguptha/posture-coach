"""Progress dashboard: turns ~/PostureCoach/log.csv and your body-scan history
into a single self-contained HTML page (no internet needed to view it)."""
import csv
import datetime as dt
import html
import os

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_log(path):
    rows = []
    try:
        with open(path) as f:
            for r in csv.DictReader(f):
                try:
                    rows.append(dict(date=r["date"], time=r["time"], good=float(r["good_s"]), total=float(r["total_s"]),
                                     alerts=int(r["alerts"]), locks=int(r["locks"]),
                                     score=float(r["avg_score"]) if r.get("avg_score") else None))
                except (KeyError, ValueError):
                    continue
    except OSError:
        pass
    return rows


def summarize(rows, today=None, days=30, good_day=0.7):
    today = today or dt.date.today()
    by_day, heat = {}, {}
    for r in rows:
        d = by_day.setdefault(r["date"], dict(good=0.0, total=0.0, alerts=0, locks=0))
        d["good"] += r["good"]; d["total"] += r["total"]; d["alerts"] += r["alerts"]; d["locks"] += r["locks"]
        try:
            wd = dt.date.fromisoformat(r["date"]).weekday()
            hr = int(r["time"].split(":")[0])
        except ValueError:
            continue
        h = heat.setdefault((wd, hr), [0.0, 0.0])
        h[0] += r["good"]; h[1] += r["total"]
    daily = []
    for i in range(days - 1, -1, -1):
        day = today - dt.timedelta(days=i)
        d = by_day.get(day.isoformat())
        daily.append(dict(date=day.isoformat(), good_pct=(d["good"] / d["total"]) if d and d["total"] >= 300 else None,
                          minutes=round(d["total"] / 60) if d else 0, alerts=d["alerts"] if d else 0,
                          locks=d["locks"] if d else 0))
    # streak: consecutive tracked days (>= 5 min) ending today/yesterday with good share >= good_day
    streak = 0
    for d in reversed(daily):
        if d["good_pct"] is None:
            if d["date"] == today.isoformat():
                continue
            break
        if d["good_pct"] >= good_day:
            streak += 1
        else:
            break
    tracked = [d for d in daily if d["good_pct"] is not None]
    last7 = [d["good_pct"] for d in daily[-7:] if d["good_pct"] is not None]
    prev7 = [d["good_pct"] for d in daily[-14:-7] if d["good_pct"] is not None]
    worst = None
    cells = {k: v[0] / v[1] for k, v in heat.items() if v[1] >= 600}
    if cells:
        (wd, hr), pct = min(cells.items(), key=lambda kv: kv[1])
        worst = dict(weekday=WEEKDAYS[wd], hour=hr, good_pct=pct)
    return dict(daily=daily, heat=cells, streak=streak, worst=worst,
                week=sum(last7) / len(last7) if last7 else None,
                prev_week=sum(prev7) / len(prev7) if prev7 else None,
                tracked_days=len(tracked),
                hours=round(sum(d["minutes"] for d in daily) / 60, 1))


def _pct(v):
    return "–" if v is None else f"{v * 100:.0f}%"


def _colour(p):
    if p is None:
        return "var(--empty)"
    if p >= 0.8:
        return "var(--good)"
    if p >= 0.6:
        return "var(--warn)"
    return "var(--bad)"


def _daily_svg(daily):
    w, h, pad = 720, 200, 28
    bw = (w - pad) / len(daily)
    parts = [f'<svg viewBox="0 0 {w} {h + 24}" role="img" aria-label="Good posture share per day">']
    for y in (0.5, 0.8, 1.0):
        yy = h - y * (h - 10)
        parts.append(f'<line x1="{pad}" x2="{w}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>'
                     f'<text x="0" y="{yy + 4:.1f}" class="ax">{int(y * 100)}%</text>')
    for i, d in enumerate(daily):
        x = pad + i * bw + 2
        p = d["good_pct"]
        bh = 3 if p is None else max(3, p * (h - 10))
        parts.append(f'<rect x="{x:.1f}" y="{h - bh:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" rx="3" fill="{_colour(p)}">'
                     f'<title>{d["date"]}: {_pct(p)} good, {d["minutes"]} min, {d["alerts"]} alerts</title></rect>')
        if i % 7 == len(daily) % 7 or i == len(daily) - 1:
            parts.append(f'<text x="{x + (bw - 4) / 2:.1f}" y="{h + 18}" class="ax" text-anchor="middle">{d["date"][5:]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _heat_table(cells):
    hours = range(7, 24)
    head = "".join(f"<th>{hr}</th>" for hr in hours)
    rows = []
    for wd, name in enumerate(WEEKDAYS):
        tds = []
        for hr in hours:
            p = cells.get((wd, hr))
            tip = f"{name} {hr}:00 · {_pct(p)} good" if p is not None else f"{name} {hr}:00 · no data"
            tds.append(f'<td style="background:{_colour(p)}" title="{tip}"></td>')
        rows.append(f"<tr><th>{name}</th>{''.join(tds)}</tr>")
    return f'<table class="heat"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _scan_rows(history):
    if not history:
        return "<p class='mut'>No body scans yet. Press B in the app.</p>"
    trs = []
    for h in history[-8:]:
        when = dt.datetime.fromtimestamp(h["t"]).strftime("%d %b %Y")
        neck = f"{h['neck']:.0f}°" if "neck" in h else "–"
        torso = f"{h['torso']:.0f}°" if "torso" in h else "–"
        tilt = f"{h.get('shoulder_tilt', 0):.0f}°"
        trs.append(f"<tr><td>{when}</td><td class='n'>{neck}</td><td class='n'>{torso}</td><td class='n'>{tilt}</td></tr>")
    return ("<table class='scans'><thead><tr><th>Scan</th><th class='n'>Head forward</th><th class='n'>Upper back</th>"
            "<th class='n'>Shoulder tilt</th></tr></thead><tbody>" + "".join(trs) + "</tbody></table>")


def render_html(summary, profile=None):
    profile = profile or {}
    s = summary
    change = ""
    if s["week"] is not None and s["prev_week"] is not None:
        diff = (s["week"] - s["prev_week"]) * 100
        change = f"{'+' if diff >= 0 else '−'}{abs(diff):.0f} pts vs the week before"
    worst = ""
    if s["worst"]:
        w = s["worst"]
        worst = (f"Your weakest time is <b>{w['weekday']} around {w['hour']}:00</b> "
                 f"({_pct(w['good_pct'])} good). Plan a break or a standing block there.")
    t = profile.get("targets") or {}
    target = (f"Current targets: head ≤{t['neck_target']:.0f}°, back {t['torso_min']:.0f} to {t['torso_max']:.0f}°."
              if t else "")
    title = f"{_pct(s['week'])} good posture this week" if s["week"] is not None else "Your posture progress"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PostureCoach progress</title>
<style>
:root{{color-scheme:light dark;--bg:light-dark(#fff,#101418);--ink:light-dark(#101418,#eef1f4);--mut:light-dark(#5b6670,#9aa5b0);
--line:light-dark(#e3e6e9,#2a3138);--card:light-dark(#f5f6f7,#171d23);--good:#17a865;--warn:#e8a317;--bad:#e5484d;--empty:light-dark(#e9ecef,#232a31)}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:32px 20px}}h1{{font-size:40px;line-height:1.05;margin:0 0 6px}}
h2{{font-size:20px;margin:32px 0 10px}}.mut{{color:var(--mut)}}
.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:20px 0}}
.kpi{{background:var(--card);border-radius:12px;padding:14px}}.kpi b{{display:block;font-size:28px;font-variant-numeric:tabular-nums}}
.kpi span{{font-size:13px;color:var(--mut)}}@media(max-width:640px){{.kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
svg{{width:100%;height:auto}}.grid{{stroke:var(--line)}}.ax{{font-size:11px;fill:var(--mut)}}
.heatwrap{{overflow-x:auto}}table.heat{{border-collapse:separate;border-spacing:3px;font-size:11px}}
.heat td{{width:26px;height:20px;border-radius:4px}}.heat th{{color:var(--mut);font-weight:500;text-align:right;padding-right:4px}}
table.scans{{border-collapse:collapse;width:100%;font-size:15px}}.scans td,.scans th{{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left}}
.n{{text-align:right!important;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class="mut">{html.escape(change)}</p>
<div class="kpis">
 <div class="kpi"><b>{s['streak']}</b><span>day streak (≥70% good)</span></div>
 <div class="kpi"><b>{s['tracked_days']}</b><span>days tracked (last 30)</span></div>
 <div class="kpi"><b>{s['hours']}</b><span>hours monitored</span></div>
 <div class="kpi"><b>{sum(d['locks'] for d in s['daily'])}</b><span>screen locks</span></div>
</div>
<h2>Good posture per day</h2>
{_daily_svg(s['daily'])}
<h2>When you slouch</h2>
<p class="mut">{worst or 'Needs at least 10 minutes in an hour slot before it shows here.'}</p>
<div class="heatwrap">{_heat_table(s['heat'])}</div>
<h2>Body scans</h2>
{_scan_rows(profile.get('history', []))}
<p class="mut">{html.escape(target)}</p>
<p class="mut" style="margin-top:32px;font-size:13px">Generated {dt.datetime.now():%d %b %Y %H:%M} from data on this Mac. Camera estimates, not a medical assessment.</p>
</main></body></html>"""


def write_report(log_path, profile, out_path, today=None):
    html_text = render_html(summarize(load_log(log_path), today=today), profile)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(html_text)
    return out_path
