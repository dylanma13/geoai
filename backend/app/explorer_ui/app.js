"use strict";
const $ = (id) => document.getElementById(id);
const previewData = window.GEOAI_EXAMPLES;
const world = new World($("earth"));
let current = null,
  model = "compass",
  index = 0,
  url = null,
  busy = false,
  timeout = 0;
const modes = [
  "compass",
  "meridian",
  "atlas",
  "ensemble",
  "regional",
  "refined",
  "balanced",
  "combined",
  "adaptive",
  "original",
  "tuned",
  "detail",
  "deep",
];
const preferred = new URLSearchParams(location.search).get("model");
let lastMode = modes.includes(preferred) ? preferred : "compass";
const button = (k) => $(k === "detail" ? "hd" : k);
$("high").checked = ["detail", "deep"].includes(lastMode);
const mobile = () => matchMedia("(max-width:900px)").matches;
function message(text) {
  clearTimeout(timeout);
  $("toast").textContent = text;
  $("toast").hidden = false;
  timeout = setTimeout(() => ($("toast").hidden = true), 2300);
}
function error(text = "") {
  $("error").textContent = text;
  $("error").hidden = !text;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.append(use);
  return svg;
}
async function setup() {
  try {
    const health = previewData
      ? {
          weights_present: true,
          export_present: !!previewData.forest.combined,
          references_present: !!previewData.forest.compass,
        }
      : await fetch("/health").then((r) => r.json());
    if (!health.weights_present) throw Error("Missing weights");
    $("health").textContent = previewData ? "Example viewer" : "Running locally";
    const full = health.export_present && health.references_present;
    $("health").title = full
      ? "Reference models available"
      : health.export_present
        ? "Tuned heads available"
        : "Original and Balanced";
    if (!full) {
      $("high").checked = false;
      $("high").disabled = true;
      $("high").parentElement.title = "Requires the optional reference models";
    }
  } catch {
    $("health").textContent = "Check setup";
    $("health").classList.add("off");
  }
  try {
    const list = previewData
      ? Object.keys(previewData)
      : await fetch("/examples").then((r) => r.json());
    for (const id of list) {
      const btn = document.createElement("button"),
        img = new Image(),
        name = document.createElement("span");
      name.textContent = id[0].toUpperCase() + id.slice(1);
      img.alt = "";
      img.src = previewData ? previewData[id].image : "/examples/" + id;
      btn.append(img, name);
      btn.onclick = () => sample(id);
      $("thumbs").append(btn);
    }
    $("samples").hidden = !list.length;
  } catch {
    /* Optional local archive. Upload does not depend on it. */
  }
}
function screen() {
  if (!current) return;
  updateCredit();
  const output = current[model],
    point = output.places[index];
  $("models").hidden = !current.tuned && !current.balanced;
  if (current.tuned) $("tuned").textContent = "Tuned · E" + current.epoch;
  for (const key of modes) {
    button(key).hidden = !current[key];
    button(key).setAttribute("aria-pressed", String(model === key));
  }
  const more = $("moreModes");
  more.replaceChildren();
  more.add(new Option("More models…", ""));
  more.options[0].disabled = true;
  for (const k of ["deep", ...modes.slice(2, -1)])
    if (current[k]) more.add(new Option(button(k).textContent, k));
  more.value = ["compass", "meridian"].includes(model) ? "" : model;
  more.classList.toggle("selected", !!more.value);
  more.onchange = () => button(more.value).click();
  $("confidence").hidden = index !== 0 || !Number.isFinite(output.p200);
  if (!$("confidence").hidden) {
    const percent = Math.round(output.p200 * 100) + "%";
    $("chance").textContent = percent;
    $("fill").style.width = percent;
  }
  $("rank").textContent = index ? "Alternative " + index + " · near" : "Top estimate · near";
  $("place").textContent = point.nearby_place;
  $("country").textContent = point.place_country;
  $("distance").textContent = point.distance_to_place_km.toLocaleString() + " km from pin";
  $("distance").removeAttribute("title");
  if (previewData && Number.isFinite(point.error_km)) {
    $("distance").textContent =
      point.error_km.toLocaleString(undefined, { maximumFractionDigits: 1 }) + " km GPS error";
    $("distance").title = "Distance from this estimated pin to the recorded GPS position";
  }
  const coord = (n, axis) => Math.abs(n).toFixed(4) + "° " + axis[Number(n < 0)];
  $("coordtext").textContent = coord(point.latitude, "NS") + "  " + coord(point.longitude, "EW");
  const primary = current.default || "balanced",
    label = primary[0].toUpperCase() + primary.slice(1);
  const origin = current[primary].places[0],
    pin = point;
  const a = origin.latitude * DEG,
    b = pin.latitude * DEG;
  const d =
    Math.sin((a - b) / 2) ** 2 +
    Math.cos(a) * Math.cos(b) * Math.sin(((origin.longitude - pin.longitude) * DEG) / 2) ** 2;
  const gap = 12742 * Math.asin(Math.sqrt(clamp(d, 0, 1)));
  $("comparison").textContent =
    model === primary && !index
      ? label + " · default"
      : gap.toLocaleString(undefined, { maximumFractionDigits: 1 }) + " km from " + label;
  if (!index && model === "adaptive")
    $("comparison").textContent =
      "Using " + (current.adaptive_source === "balanced" ? "Balanced" : "Balanced + Tuned");
  $("alternatives").replaceChildren();
  output.places.forEach((p, i) => {
    if (i === index) return;
    const b = document.createElement("button"),
      number = document.createElement("span"),
      text = document.createElement("b");
    number.textContent = "0" + (i + 1);
    text.textContent = p.nearby_place + ", " + p.place_country;
    b.title = (i ? "Alternative " + i : "Top estimate") + " near " + text.textContent;
    b.append(number, text, icon("chevron"));
    b.onclick = () => {
      index = i;
      screen();
    };
    $("alternatives").append(b);
  });
  $("time").textContent = previewData
    ? "Saved result"
    : (current.deep ? "Extra" : current.detail ? "5" : "4") +
      " views · " +
      (current.elapsed_ms / 1000).toFixed(2) +
      " s";
  const count = current.objects?.length || 0,
    words = current.signs?.lines?.length || 0;
  $("scene").textContent = current.warnings.length
    ? "Check scene details"
    : count || words
      ? [
          count ? count + " object" + (count === 1 ? "" : "s") : "",
          words ? words + " text region" + (words === 1 ? "" : "s") : "",
        ]
          .filter(Boolean)
          .join(" · ")
      : "Scene details";
  world.select(output, index);
  syncCompare();
  $("heat").hidden = false;
  $("legend").hidden = !world.heat;
}
function reset(auto = false) {
  if (!auto) stopTour();
  current = null;
  index = 0;
  model = "compass";
  $("source").removeAttribute("src");
  $("detail").removeAttribute("src");
  if (url?.startsWith("blob:")) URL.revokeObjectURL(url);
  url = null;
  $("notes").replaceChildren();
  const c = $("boxes");
  c.width = c.width;
  $("work").hidden = $("results").hidden = $("legend").hidden = $("heat").hidden = true;
  $("start").hidden = false;
  closeCompare();
  truthPin = null;
  $("ground").reset();
  $("compare").hidden = true;
  world.select(null);
  error();
}
function lock(value) {
  busy = value;
  for (const name of ["replace", "choose", "new", "preview", "settings"]) $(name).disabled = value;
  for (const btn of $("thumbs").children) btn.disabled = value;
}
async function sample(id) {
  if (busy) return;
  if (previewData) {
    reset(tour.tick);
    current = previewData[id];
    model = current[lastMode] ? lastMode : current.default || "balanced";
    $("start").hidden = true;
    $("work").hidden = $("results").hidden = false;
    $("source").src = url = current.image;
    screen();
    if (mobile() && !tour.active) $("prediction").scrollIntoView({ block: "start" });
    return;
  }
  lock(true);
  let photo;
  try {
    const r = await fetch("/examples/" + id);
    if (!r.ok) throw Error();
    photo = await r.blob();
  } catch {
    error("Example unavailable. Choose a local photo.");
  } finally {
    lock(false);
  }
  if (photo) analyze(photo, id);
}
async function analyze(file, exampleId) {
  if (previewData) {
    message("Run the local app to upload your own photos.");
    return;
  }
  if (!file || busy) return;
  if (
    !["image/jpeg", "image/png", "image/webp"].includes(file.type) ||
    file.size > 15 * 1024 * 1024 ||
    !file.size
  ) {
    error("Choose a JPEG, PNG or WebP photo up to 15 MB.");
    return;
  }
  lock(true);
  reset();
  document.body.classList.add("locating");
  $("start").hidden = true;
  $("work").hidden = $("loading").hidden = false;
  $("source").src = url = URL.createObjectURL(file);
  try {
    const params = new URLSearchParams({
      objects: $("objects").checked,
      text: $("ocr").checked,
      high_resolution: $("high").checked,
    });
    const res = await fetch("/predict?" + params, {
      method: "POST",
      headers: { "Content-Type": file.type },
      body: file,
    });
    const body = await res.json();
    if (!res.ok) throw Error(body.detail || "Could not locate this image.");
    current = body;
    // Only built-in examples get a comparison pin, after the server returns.
    if (exampleId && sampleCredits[exampleId]) Object.assign(current, sampleCredits[exampleId]);
    model = current[lastMode] ? lastMode : current.default || "balanced";
    $("results").hidden = false;
    screen();
    if (mobile() && !tour.active)
      $("prediction").scrollIntoView({
        block: "start",
        behavior: world.reduced.matches ? "instant" : "smooth",
      });
  } catch (e) {
    reset();
    error(
      e instanceof TypeError
        ? "Connection lost. Check the GeoAI terminal and try again."
        : e.message,
    );
  } finally {
    lock(false);
    document.body.classList.remove("locating");
    $("loading").hidden = true;
  }
}
$("file").onchange = (e) => {
  analyze(e.target.files[0]);
  e.target.value = "";
};
$("replace").onclick = $("choose").onclick = () => $("file").click();
$("new").onclick = () => {
  reset();
  $("choose").focus({ preventScroll: true });
  window.scrollTo(0, 0);
};
window.addEventListener("paste", (e) => {
  if (!busy && !$("dialog").open && e.clipboardData.files[0]) analyze(e.clipboardData.files[0]);
});
window.ondragover = (e) => {
  e.preventDefault();
  if (e.dataTransfer.types.includes("Files") && !busy && !$("dialog").open)
    $("drop").hidden = false;
};
window.ondragleave = (e) => {
  if (!e.relatedTarget) $("drop").hidden = true;
};
window.ondrop = (e) => {
  e.preventDefault();
  $("drop").hidden = true;
  if (!$("dialog").open) analyze(e.dataTransfer.files[0]);
};
for (const key of modes)
  button(key).onclick = () => {
    lastMode = model = key;
    index = 0;
    screen();
  };
$("replay").onclick = () => {
  if (mobile()) $("stage").scrollIntoView({ block: "center" });
  world.home(true);
};
$("coords").onclick = async () => {
  const p = current[model].places[index],
    coords = p.latitude + ", " + p.longitude;
  try {
    await navigator.clipboard.writeText(coords);
    message("Coordinates copied");
  } catch {
    window.prompt("Copy the estimated coordinates", coords);
  }
};
for (const name of ["sphere", "map"])
  $(name).onclick = () => {
    world.flat = name === "map";
    $("spin").hidden = world.flat;
    $("disk").classList.toggle("flat", world.flat);
    $("sphere").setAttribute("aria-pressed", String(!world.flat));
    $("map").setAttribute("aria-pressed", String(world.flat));
    document.querySelector(".gesture").textContent = world.flat
      ? "Drag to pan  /  Scroll to zoom"
      : "Drag to rotate  /  Scroll to zoom";
    world.home();
    if (isComparing()) syncCompare();
  };
$("spin").onclick = () => world.toggle();
$("home").onclick = () => world.home();
$("in").onclick = () => world.scale(1.55);
$("out").onclick = () => world.scale(1 / 1.55);
$("heat").onclick = () => {
  world.heat = !world.heat;
  $("heat").setAttribute("aria-pressed", String(world.heat));
  $("legend").hidden = !world.heat;
  world.draw();
};
$("screen").hidden = !document.fullscreenEnabled;
$("screen").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    message("Use the browser fullscreen command.");
  }
};
function dialog(section, title) {
  for (const id of ["guide", "optionsPane", "inspection"]) $(id).hidden = section !== id;
  $("dialog").classList.toggle("wide", section === "inspection");
  $("title").textContent = title;
  $("dialog").showModal();
}
$("close").onclick = $("done").onclick = () => $("dialog").close();
$("help").onclick = () => dialog("guide", "How GeoAI works");
$("settings").onclick = () => dialog("optionsPane", "Analysis settings");
function preset() {
  const modes = [
    $("high").checked ? "Detail" : "",
    $("objects").checked ? "Objects" : "",
    $("ocr").checked ? "Text" : "",
  ].filter(Boolean);
  $("preset").textContent = modes.join(" + ") || "Location only";
}
$("high").onchange = $("objects").onchange = $("ocr").onchange = preset;
function drawBoxes() {
  if (!current || !$("detail").clientWidth) return;
  const canvas = $("boxes"),
    ctx = canvas.getContext("2d");
  const w = (canvas.width = 2 * $("detail").clientWidth),
    h = (canvas.height = 2 * $("detail").clientHeight);
  ctx.lineWidth = 4;
  ctx.strokeStyle = "#73ffcd";
  for (const {
    box: [x, y, r, b],
  } of current.objects || [])
    ctx.strokeRect(x * w, y * h, (r - x) * w, (b - y) * h);
  ctx.strokeStyle = "#ffd170";
  for (const { box } of current.signs?.lines || []) {
    ctx.beginPath();
    for (const [x, y] of box) ctx.lineTo(x * w, y * h);
    ctx.closePath();
    ctx.stroke();
  }
}
new ResizeObserver(drawBoxes).observe($("detail"));
$("detail").onload = drawBoxes;
$("inspect").onclick = $("preview").onclick = () => {
  if (!current) return;
  $("detail").src = url;
  $("notes").replaceChildren();
  function note(text) {
    const p = document.createElement("p");
    p.textContent = text;
    $("notes").append(p);
  }
  if (current.objects) {
    const counts = new Map();
    current.objects.forEach((o) => counts.set(o.label, (counts.get(o.label) || 0) + 1));
    note(
      counts.size
        ? "Green boxes · " + [...counts].map(([key, n]) => key + " × " + n).join("  /  ")
        : "No supported street objects detected.",
    );
  }
  if (current.signs) {
    const { language, lines } = current.signs;
    note(language.name + " · " + language.reason);
    if (lines.length) note("Amber outlines · " + lines.map((l) => l.text).join("  /  "));
  }
  current.warnings.forEach(note);
  renderViews();
  note(
    "Each crop is scored on its own. Select one to compare its pin. Detection boxes and text are shown for context.",
  );
  dialog("inspection", "Scene details");
  drawBoxes();
};
if (previewData) {
  $("intro").textContent =
    "Explore four saved predictions. Open the local GeoAI app to analyze your own photos.";
  $("settings").parentElement.hidden = true;
  $("tour").hidden = false;
  const example = $("choose");
  example.querySelector("b").textContent = "A road through the forest";
  example.querySelector("small").textContent = "Compare predictions on the globe";
  example.querySelector(".cta").replaceChildren(icon("globe"), "View prediction");
  example.onclick = () => sample("forest");
  example.classList.add("saved");
  example.style.backgroundImage =
    "linear-gradient(0deg,#04091ae6,#10123059),url(" + previewData.forest.image + ")";
  window.ondragover = (e) => e.preventDefault();
  $("replace").hidden = true;
  $("samples").querySelector("b").textContent = "Select a photo";
  $("samples").insertAdjacentHTML(
    "afterend",
    '<p class="previewNote">Photos via Mapillary · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></p>',
  );
  const reference = document.createElement("div");
  reference.className = "credits";
  for (const item of Object.values(previewData)) {
    const a = document.createElement("a");
    a.href = "https://www.mapillary.com/app/?pKey=" + item.key;
    a.textContent = item.by;
    reference.append(a);
  }
  $("samples").parentElement.append(reference);
}
// Comparison data is private to the current browser tab. It never enters /predict.
let truthPin = null,
  targetMode = "",
  appearance = 0;
const titleCase = (k) => (k === "deep" ? "Deep scan" : k[0].toUpperCase() + k.slice(1));
const colors = ["Twilight", "Daylight", "Midnight"];
$("appearance").onclick = () => {
  world.appearance = appearance = (appearance + 1) % 3;
  $("appearance").title = "Globe style · " + colors[appearance];
  message(colors[appearance]);
  world.draw();
};
const isComparing = () => !$("dock").hidden;
const pinOf = () => current[model].places[index];
function closeCompare() {
  $("compare").setAttribute("aria-pressed", "false");
  $("dock").hidden = true;
  world.link = null;
  world.draw();
}
function vector(p) {
  let a = p.latitude * DEG,
    b = p.longitude * DEG;
  return [Math.cos(a) * Math.cos(b), Math.cos(a) * Math.sin(b), Math.sin(a)];
}
function route(p, q) {
  const v = vector(p),
    w = vector(q),
    dot = clamp(
      v.reduce((s, x, i) => s + x * w[i], 0),
      -1,
      1,
    ),
    d = Math.acos(dot);
  let y = w.map((x, i) => x - dot * v[i]);
  if (Math.hypot(...y) < 1e-9) y = Math.abs(v[0]) > 0.6 ? [-v[1], v[0], 0] : [0, -v[2], v[1]];
  const r = Math.hypot(...y);
  const path = Array.from({ length: 129 }, (_, i) => {
    const a = (d * i) / 128,
      [x, z, h] = v.map((c, j) => Math.cos(a) * c + (Math.sin(a) * y[j]) / r);
    return [Math.atan2(h, Math.hypot(x, z)) / DEG, Math.atan2(z, x) / DEG];
  });
  return { path, km: d * 6371, other: q };
}
function drawPair(world, g, w, h) {
  g.save();
  const scale = w / world.canvas.clientWidth;
  g.lineWidth = 1.6 * scale;
  g.lineCap = "round";
  g.strokeStyle = "#f2f8ff";
  g.shadowBlur = 3 * scale;
  g.shadowColor = "#05122d";
  let last = null;
  g.setLineDash([5 * scale, 4 * scale]);
  g.lineDashOffset = -world.phase * 45;
  g.beginPath();
  for (const pt of world.link.path) {
    const v = world.project(...pt);
    if (!v) {
      last = null;
      continue;
    }
    const x = ((v[0] + 1) * w) / 2,
      y = ((v[1] + 1) * h) / 2;
    if (!last || Math.abs(x - last[0]) > w * 0.5) g.moveTo(x, y);
    else g.lineTo(x, y);
    last = [x, y];
  }
  g.stroke();
  g.setLineDash([]);
  if (last) {
    const [x, y] = last;
    g.fillStyle = "#54f4d1";
    g.strokeStyle = "#102243";
    g.lineWidth = 2 * scale;
    g.beginPath();
    g.arc(x, y, 6.6 * scale, 0, Math.PI * 2);
    g.fill();
    g.stroke();
    g.strokeStyle = "#83ffdbbd";
    g.beginPath();
    g.arc(x, y, 10 * scale, 0, Math.PI * 2);
    g.stroke();
  }
  g.restore();
}
const viewNames = () => [
  "Center",
  "Zoom",
  ...($("source").naturalHeight > $("source").naturalWidth ? ["Top", "Bottom"] : ["Left", "Right"]),
];
function syncCompare() {
  $("compare").hidden = false;
  if (!isComparing()) return;
  const select = $("against");
  select.replaceChildren();
  const option = (key, name) => select.add(new Option(name, key));
  if (current.actual) option("actual", "Recorded GPS");
  for (const k of modes) if (current[k] && (k !== model || index)) option(k, titleCase(k));
  (current.views || []).forEach((v, i) => option("view" + i, viewNames()[i] + " crop"));
  option("manual", "Known coordinates");
  if (!Array.from(select.options).some((o) => o.value === targetMode))
    targetMode = select.options[0].value;
  select.value = targetMode;
  const manual = targetMode === "manual";
  $("ground").hidden = !manual;
  let p = manual
    ? truthPin
    : targetMode === "actual"
      ? current.actual
      : targetMode.startsWith("view")
        ? current.views[+targetMode.slice(4)].point
        : current[targetMode].places[0];
  $("gapLine").hidden = !p;
  world.link = p ? route(pinOf(), p) : null;
  if (p) {
    const gap = world.link.km,
      real = manual || targetMode === "actual";
    $("gapName").textContent = real
      ? "GeoScore " + Math.round(5000 * Math.exp(-gap / 1492.7)).toLocaleString() + " / 5,000"
      : p.nearby_place + ", " + p.place_country;
    $("gap").textContent =
      gap.toLocaleString(undefined, { maximumFractionDigits: 1 }) +
      " km " +
      (real ? "error" : "apart");
    const start = pinOf(),
      lat = start.latitude * DEG,
      end = p.latitude * DEG,
      delta = (p.longitude - start.longitude) * DEG;
    const angle =
      (360 +
        Math.atan2(
          Math.sin(delta) * Math.cos(end),
          Math.cos(lat) * Math.sin(end) - Math.sin(lat) * Math.cos(end) * Math.cos(delta),
        ) /
          DEG) %
      360;
    $("direction").hidden = gap < 0.001 || gap > Math.PI * 6371 - 0.001;
    $("direction").title = "Initial bearing from estimate · " + (Math.round(angle) % 360) + "°";
    $("azimuth").style.transform = "rotate(" + angle + "deg)";
    $("degrees").textContent = (Math.round(angle) % 360) + "°";
    // Frame both endpoints. A tight pair remains nearly coincident on a world map.
    const mid = world.link.path[64];
    if (world.flat || gap < 19200) {
      const zoom = clamp(
        (world.flat ? 1.15 : 0.69) / Math.max(0.08, Math.sin(gap / 12742)),
        1,
        world.flat ? 3 : 2.2,
      );
      const frame = {
        lon: world.lon,
        lat: world.lat,
        zoom: world.zoom,
        delta: wrap(mid[1] - world.lon),
        toLat: world.flat ? clamp(mid[0], -90 * (1 - 1 / zoom), 90 * (1 - 1 / zoom)) : mid[0],
        toZoom: zoom,
        start: performance.now(),
        duration: 800,
      };
      world.zoomMotion = null;
      if (world.reduced.matches) {
        world.flight = null;
        world.lat = frame.toLat;
        world.lon = wrap(mid[1]);
        world.zoom = zoom;
      } else world.flight = frame;
    }
  }
  world.draw();
}
function openCompare(target) {
  targetMode = target || "";
  $("compare").setAttribute("aria-pressed", "true");
  $("dock").hidden = false;
  syncCompare();
}
$("against").onchange = () => {
  targetMode = $("against").value;
  syncCompare();
};
$("ground").onsubmit = (e) => {
  e.preventDefault();
  const [a, b] = $("ground").querySelectorAll("input");
  if (a.checkValidity() && b.checkValidity()) {
    truthPin = { latitude: a.valueAsNumber, longitude: b.valueAsNumber };
    syncCompare();
  }
};
$("endCompare").onclick = () => {
  closeCompare();
  world.home();
  $("compare").focus({ preventScroll: true });
};
$("compare").onclick = () => {
  if (isComparing()) $("endCompare").click();
  else openCompare(current.actual ? "actual" : model === "compass" ? "meridian" : "compass");
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !$("dialog").open && isComparing()) $("endCompare").click();
});
function renderViews() {
  const holder = $("views");
  holder.replaceChildren();
  holder.hidden = !current.views?.length;
  const item = $("source"),
    names = viewNames();
  (current.views || []).forEach(({ box, point }, i) => {
    let btn = document.createElement("button"),
      pic = document.createElement("canvas"),
      name = document.createElement("b"),
      info = document.createElement("span");
    const [x, y, r, b] = box;
    pic.width = pic.height = 224;
    pic
      .getContext("2d")
      .drawImage(
        item,
        x * item.naturalWidth,
        y * item.naturalHeight,
        (r - x) * item.naturalWidth,
        (b - y) * item.naturalHeight,
        0,
        0,
        224,
        224,
      );
    name.textContent = names[i];
    info.textContent = point.nearby_place + ", " + point.place_country;
    btn.append(pic, name, info);
    btn.title = "Compare " + info.textContent;
    btn.onclick = () => {
      $("dialog").close();
      openCompare("view" + i);
      if (mobile()) $("stage").scrollIntoView({ block: "center" });
    };
    holder.append(btn);
  });
}
// Build the keepsake entirely on-device, including the currently selected pin.
$("savecard").onclick = async () => {
  if (!current) return;
  const p = pinOf(),
    pic = $("source"),
    canvas = document.createElement("canvas");
  if (!pic.naturalWidth || !world.texture) {
    message("The image is still loading.");
    return;
  }
  canvas.width = 1600;
  canvas.height = 1000;
  const g = canvas.getContext("2d");
  g.fillStyle = "#0a1122";
  g.fillRect(0, 0, 1600, 1000);
  const sw = pic.naturalWidth,
    sh = pic.naturalHeight,
    k = Math.max(1600 / sw, 685 / sh);
  g.drawImage(pic, (1600 / k - sw) / -2, (685 / k - sh) / -2, 1600 / k, 685 / k, 0, 0, 1600, 685);
  const shade = g.createLinearGradient(0, 400, 0, 690);
  shade.addColorStop(0, "#0a112200");
  shade.addColorStop(1, "#0a1122");
  g.fillStyle = shade;
  g.fillRect(0, 400, 1600, 291);
  g.fillStyle = "#bfb2ff";
  g.font = "600 25px system-ui";
  g.fillText(
    "GEOAI     /     " +
      titleCase(model).toUpperCase() +
      "     /     " +
      (index ? "ALTERNATIVE " + index : "ESTIMATE"),
    72,
    675,
  );
  g.font = "650 78px system-ui";
  g.fillStyle = "white";
  g.fillText(p.nearby_place, 68, 767, 920);
  g.font = "38px system-ui";
  g.fillText(p.place_country, 72, 830, 900);
  g.font = "30px monospace";
  g.fillStyle = "#b6c5dc";
  g.fillText($("coordtext").textContent, 72, 898);
  if (current.by) {
    g.font = "18px system-ui";
    g.fillText(
      "Photo by " +
        current.by +
        " / Mapillary " +
        current.key +
        " / cropped / CC BY-SA 4.0 · creativecommons.org/licenses/by-sa/4.0/",
      72,
      963,
      1180,
    );
  }
  g.font = "18px system-ui";
  g.fillText("Natural Earth", 1400, 963);
  const map = document.createElement("canvas");
  map.width = map.height = 450;
  const temp = Object.create(world);
  Object.assign(temp, {
    canvas: map,
    ctx: map.getContext("2d"),
    lut: null,
    flat: false,
    lat: p.latitude,
    lon: p.longitude,
    zoom: 1,
    point: p,
    link: null,
    flight: null,
    zoomMotion: null,
    drag: null,
    spinning: false,
    heat: true,
  });
  temp.paint(true);
  g.drawImage(map, 1060, 456, 448, 448);
  g.beginPath();
  g.arc(1284, 680, 11, 0, 2 * Math.PI);
  g.fillStyle = "#ff7449";
  g.fill();
  g.lineWidth = 4;
  g.strokeStyle = "white";
  g.stroke();
  const link = document.createElement("a");
  link.download = "GeoAI-" + model + ".png";
  link.href = canvas.toDataURL("image/png");
  link.click();
};

const sampleCredits = {
  desert: {
    by: "kaartcam",
    key: "4105150892883516",
    actual: { latitude: 30.892722135848, longitude: 35.484314250635 },
  },
  tropics: {
    by: "Roadsmoz",
    key: "721245032236530",
    actual: { latitude: -23.87608094194454, longitude: 35.33317141908244 },
  },
  street: {
    by: "yeniprimasari3094",
    key: "432511514521949",
    actual: { latitude: 2.6930892454727, longitude: 98.926680336915 },
  },
  forest: {
    by: "natfoot",
    key: "830130287589651",
    actual: { latitude: 47.447881158953, longitude: -117.73319511098 },
  },
};
function updateCredit() {
  const container = $("photoBy");
  container.replaceChildren();
  container.hidden = !current.key;
  if (!current.key) return;
  const source = document.createElement("a"),
    license = document.createElement("a");
  source.href = "https://www.mapillary.com/app/?pKey=" + encodeURIComponent(current.key);
  source.textContent = current.by + " / Mapillary";
  license.href = "https://creativecommons.org/licenses/by-sa/4.0/";
  license.textContent = "CC BY-SA 4.0";
  for (const a of [source, license]) {
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
  container.append(source, "  ·  ", license);
}
// A guided play-through of saved results. Navigation stops the timers.
const tour = { active: false, tick: false, timer: null };
function stopTour() {
  clearTimeout(tour.timer);
  tour.active = false;
  $("tourControl").hidden = true;
  document.body.classList.remove("touring");
}
function showStop(i) {
  if (!tour.active) return;
  const stops = ["desert", "tropics", "street", "forest"];
  if (i === stops.length) {
    stopTour();
    return;
  }
  tour.tick = true;
  sample(stops[i]);
  tour.tick = false;
  $("tourControl").textContent = "Stop tour · " + (i + 1) + " / 4";
  if (mobile()) $("prediction").scrollIntoView({ block: "start" });
  world.home(true);
  tour.timer = setTimeout(() => {
    openCompare("actual");
    if (mobile())
      $("stage").scrollIntoView({
        block: "center",
        behavior: world.reduced.matches ? "instant" : "smooth",
      });
    tour.timer = setTimeout(() => showStop(i + 1), 4600);
  }, 4100);
}
$("tour").onclick = () => {
  if (!previewData) return;
  tour.active = true;
  $("tourControl").hidden = false;
  document.body.classList.add("touring");
  showStop(0);
};
$("tourControl").onclick = stopTour;
window.addEventListener(
  "pointerdown",
  (e) => {
    if (tour.active && e.target !== $("tourControl")) stopTour();
  },
  true,
);
window.addEventListener(
  "keydown",
  () => {
    if (tour.active) stopTour();
  },
  true,
);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopTour();
});

preset();
setup();
