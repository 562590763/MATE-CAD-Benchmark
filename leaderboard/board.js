const body = document.querySelector("#rankings");
const notice = document.querySelector("#notice");
const search = document.querySelector("#model-search");
let rows = [];

function cell(row, className, value) {
  const element = row.insertCell();
  element.className = className;
  element.textContent = value;
  return element;
}

function render() {
  const query = search.value.trim().toLowerCase();

  const fragment = document.createDocumentFragment();
  rows.forEach((result, index) => {
    if (!result.model.toLowerCase().includes(query)) return;

    const row = document.createElement("tr");
    if (index === 0) row.classList.add("leader");
    cell(row, "rank", String(index + 1).padStart(2, "0"));
    cell(row, "model", result.model);

    const measure = document.createElement("div");
    const track = document.createElement("div");
    const fill = document.createElement("div");
    const score = document.createElement("b");
    measure.className = "measure";
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    fill.className = "fill";
    fill.style.setProperty("--value", `${result.mean_aqs * 100}%`);
    score.textContent = result.mean_aqs.toFixed(3);

    track.append(fill);
    measure.append(track, score);
    cell(row, "aqs", "").append(measure);
    const successes = Math.round(result.suc * result.case_count);
    cell(row, "suc", `${successes}/${result.case_count} · ${(result.suc * 100).toFixed(1)}%`);
    fragment.append(row);
  });
  body.replaceChildren(fragment);
  notice.hidden = body.rows.length > 0;
  notice.textContent = "No matching models.";
}

async function start() {
  const response = await fetch("leaderboard/leaderboard.csv");
  if (!response.ok) throw new Error(`Leaderboard CSV returned ${response.status}`);
  const [header, ...lines] = (await response.text()).trim().split(/\r?\n/);
  if (header !== "rank,model,mean_aqs,suc,case_count") throw new Error("Unexpected leaderboard columns");
  rows = lines.map((line) => {
    const [rank, model, mean_aqs, suc, case_count] = line.split(",");
    return { rank: Number(rank), model, mean_aqs: Number(mean_aqs), suc: Number(suc), case_count: Number(case_count) };
  }).sort((a, b) => b.mean_aqs - a.mean_aqs || a.rank - b.rank);
  if (!rows.length) throw new Error("Empty leaderboard");

  const topAqs = rows[0];
  const topSuc = rows.reduce((highest, result) => result.suc > highest.suc ? result : highest);
  document.querySelector("#top-aqs").textContent = topAqs.mean_aqs.toFixed(3);
  document.querySelector("#top-aqs-model").textContent = topAqs.model;
  document.querySelector("#top-suc").textContent = `${(topSuc.suc * 100).toFixed(1)}%`;
  document.querySelector("#top-suc-model").textContent = topSuc.model;
  document.querySelector("#case-count").textContent = topAqs.case_count;

  search.addEventListener("input", render);
  render();
}

start().catch(() => {
  notice.textContent = "Results could not be loaded. The repository README lists the benchmark scores.";
});
