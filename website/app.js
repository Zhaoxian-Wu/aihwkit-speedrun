// Sticky section navigation adapted from the Scalable Analog Training website.
const links = [...document.querySelectorAll(".project-toc-nav a")];
const sections = links.map((link) => document.getElementById(link.hash.slice(1)));

function updateContents() {
  let current = sections[0];
  for (const section of sections) {
    if (section.getBoundingClientRect().top <= 125) current = section;
  }
  if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 8) {
    current = sections.at(-1);
  }
  for (const link of links) {
    const active = link.hash === `#${current.id}`;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}

let scrollFrame = 0;
window.addEventListener("scroll", () => {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    updateContents();
    scrollFrame = 0;
  });
}, { passive: true });
window.addEventListener("resize", updateContents);
updateContents();

function initThroughputChart(observations) {
  const panel = document.getElementById("throughput-interactive");
  const canvas = document.getElementById("throughput-chart");
  const select = document.getElementById("observation");
  const detail = document.getElementById("observation-detail");
  const context = canvas.getContext("2d");
  if (!context) return;

  const colors = getComputedStyle(canvas);
  const measuredColor = colors.getPropertyValue("--primary-dark").trim();
  const recordColor = colors.getPropertyValue("--analog").trim();
  const digitalColor = colors.getPropertyValue("--muted").trim();
  const gridColor = colors.getPropertyValue("--border").trim();
  const dateFormat = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "America/New_York" });
  const exact = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const times = observations.map(({ completed }) => Date.parse(completed));
  const firstTime = times[0];
  const lastTime = times.at(-1);
  const ceiling = 400000;
  let points = [];

  for (const [index, observation] of observations.entries()) {
    const day = dateFormat.format(times[index]);
    select.add(new Option(`${day} · ${observation.label}`, index));
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;

    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    context.setTransform(scale, 0, 0, scale, 0, 0);

    const left = 46;
    const right = width - 22;
    const top = 30;
    const bottom = height - 30;
    const x = (time) => left + (time - firstTime) / (lastTime - firstTime) * (right - left);
    const y = (value) => bottom - (value / ceiling) * (bottom - top);
    points = observations.map(({ samp }, index) => [x(times[index]), y(samp)]);

    context.fillStyle = digitalColor;
    context.font = "12px system-ui, sans-serif";
    context.textAlign = "left";
    context.fillText("Tokens/s", 0, 14);
    context.textAlign = "right";
    context.strokeStyle = gridColor;
    context.lineWidth = 1;
    for (let value = 0; value <= ceiling; value += 100000) {
      const position = y(value);
      context.fillText(value ? `${value / 1000}k` : "0", left - 8, position + 4);
      context.beginPath();
      context.moveTo(left, position);
      context.lineTo(right, position);
      context.stroke();
    }

    context.textAlign = "center";
    const tickCount = width < 420 ? 3 : 5;
    for (let tick = 0; tick < tickCount; tick += 1) {
      const time = firstTime + (lastTime - firstTime) * tick / (tickCount - 1);
      context.fillText(dateFormat.format(time), x(time), bottom + 20);
    }

    function drawSeries(key, color, dash, stepped = false) {
      context.beginPath();
      context.moveTo(left, y(observations[0][key]));
      for (let index = 1; index < observations.length; index += 1) {
        const position = x(times[index]);
        if (stepped) context.lineTo(position, y(observations[index - 1][key]));
        context.lineTo(position, y(observations[index][key]));
      }
      context.strokeStyle = color;
      context.lineWidth = 1.8;
      context.setLineDash(dash);
      context.stroke();
      context.setLineDash([]);
    }

    drawSeries("digital", digitalColor, [2, 4]);
    drawSeries("samp", measuredColor, [], true);
    drawSeries("record", recordColor, [6, 4]);
    context.fillStyle = measuredColor;
    for (const [px, py] of points) {
      context.beginPath();
      context.arc(px, py, 3, 0, Math.PI * 2);
      context.fill();
    }

    const [selectedX, selectedY] = points[select.selectedIndex];
    context.beginPath();
    context.arc(selectedX, selectedY, 6, 0, Math.PI * 2);
    context.fillStyle = "#fff";
    context.fill();
    context.strokeStyle = measuredColor;
    context.lineWidth = 2.5;
    context.stroke();
  }

  function showObservation() {
    const { job, seconds, samp, digital } = observations[select.selectedIndex];
    detail.textContent = `Job ${job} · ${exact.format(samp)} SAMP tokens/s · ${exact.format(digital)} digital FP32 tokens/s · ${seconds.toFixed(4)} s/update`;
    draw();
  }

  select.selectedIndex = observations.findIndex(({ job }) => job === "169878");
  select.addEventListener("change", showObservation);
  canvas.addEventListener("click", (event) => {
    const bounds = canvas.getBoundingClientRect();
    const px = event.clientX - bounds.left;
    const py = event.clientY - bounds.top;
    let closest = select.selectedIndex;
    let bestDistance = 24;
    for (const [index, [x, y]] of points.entries()) {
      const distance = Math.hypot(x - px, y - py);
      if (distance < bestDistance) {
        closest = index;
        bestDistance = distance;
      }
    }
    if (closest === select.selectedIndex) return;
    select.selectedIndex = closest;
    showObservation();
  });

  panel.hidden = false;
  showObservation();
  new ResizeObserver(draw).observe(canvas);
}

if (typeof throughputObservations !== "undefined") initThroughputChart(throughputObservations);
