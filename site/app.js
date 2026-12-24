import {
  addImage, allImages, clearImages, loadSettings, removeImage, saveSettings,
} from "./store.js";
import { $, drawDetail, drawList } from "./view.js";

const PRESETS = ["pixel_icon_64", "pixel_icon", "backdrop_strip", "portrait"];
const saved = (await loadSettings()) ?? {};
saved.specs ??= {};
saved.preset ??= PRESETS[0];
const defaults = {};
let images = [];
let selected = null;
let bridge = null;
let targets = [];
let turn = 0;

const save = () => saveSettings(saved);
const current = () => images.find((i) => i.id === selected);
const status = (text) => ($("status").textContent = text);
const pause = () => new Promise((resolve) => setTimeout(resolve, 20));
const bytesOf = async (path) => new Uint8Array(await (await fetch(path)).arrayBuffer());

function redraw() {
  drawList(images, selected, (id) => {
    selected = id;
    redraw();
    $("detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  drawDetail(current());
  $("export").disabled = !images.some((i) => i.result);
}

async function checkAll() {
  if (!bridge) return;
  const mine = ++turn;
  const spec = $("spec").value;
  for (const image of images) image.result = null;
  redraw();
  let error = "";
  for (const image of images) {
    status(`Checking ${image.name}…`);
    await pause();
    if (mine !== turn) return;
    image.result = JSON.parse(bridge.check(image.bytes, spec));
    error ||= image.result.error ?? "";
    redraw();
  }
  $("specerror").textContent = error;
  $("specerror").hidden = !error;
  status("");
}

async function reload() {
  const known = new Map(images.map((i) => [i.id, i]));
  images = (await allImages()).map((i) => known.get(i.id) ?? i);
  if (!current()) selected = images[0]?.id ?? null;
  await checkAll();
  redraw();
}

async function addFiles(files) {
  for (const file of files) {
    if (!file.type.startsWith("image/")) continue;
    // Checks and storage take the file as it is; nothing is re-encoded.
    selected = await addImage(file.name, new Uint8Array(await file.arrayBuffer()));
  }
  await reload();
}

async function addSamples() {
  const have = new Set(images.map((i) => i.name));
  for (const name of ["coin.png", "potion.png", "sword.png", "render-512.png", "sword-32px.png"]) {
    if (!have.has(name)) await addImage(name, await bytesOf(`samples/${name}`));
  }
  if (!have.has("sword-soft-resize.png")) {
    const soft = bridge.soft_resize(await bytesOf("samples/sword.png"));
    await addImage("sword-soft-resize.png", soft.toJs());
    soft.destroy();
  }
}

function showPrompt() {
  const target = targets.find((t) => t.key === $("promptkind").value);
  if (!target) return;
  const subject = $("subject").value.trim() || $("subject").placeholder;
  $("prompt").textContent =
    `${target.style}, ${subject}\n\nNegative: ${target.negative}\nRender size: ${target.render}`;
}

async function copy(text, button) {
  await navigator.clipboard.writeText(text);
  const was = button.textContent;
  button.textContent = "Copied";
  setTimeout(() => (button.textContent = was), 1200);
}

function download(name, url) {
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
}

function exportReport() {
  const report = {
    spec: $("spec").value,
    images: images.filter((i) => i.result).map((i) => {
      const { overlay, colours, ...verdict } = i.result;
      return { image: i.name, ...verdict };
    }),
  };
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  download("artgate-report.json", URL.createObjectURL(blob));
}

async function finishRender(file) {
  if (!file || !bridge) return;
  status("Finishing the render… a large one takes a while.");
  await pause();
  const key = $("finishkind").value;
  try {
    const out = bridge.finish(new Uint8Array(await file.arrayBuffer()), key);
    selected = await addImage(`${file.name.replace(/\.\w+$/, "")}-${key}.png`, out.toJs());
    out.destroy();
    // Show the result under the spec made for that size.
    const preset = targets.find((t) => t.key === key).spec.replace(".toml", "");
    choosePreset(preset);
    await reload();
    $("detail").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    status(`Could not finish: ${String(error.message).trim().split("\n").pop()}`);
  }
}

function choosePreset(name) {
  saved.preset = name;
  save();
  $("preset").value = name;
  $("spec").value = saved.specs[name] ?? defaults[name];
}

let typing;
$("spec").oninput = () => {
  saved.specs[saved.preset] = $("spec").value;
  save();
  clearTimeout(typing);
  typing = setTimeout(checkAll, 700);
};
$("preset").onchange = () => { choosePreset($("preset").value); checkAll(); };
$("reset").onclick = () => { delete saved.specs[saved.preset]; choosePreset(saved.preset); checkAll(); };
$("add").onchange = async () => { await addFiles($("add").files); $("add").value = ""; };
$("samples").onclick = async () => { if (bridge) { await addSamples(); await reload(); } };
$("clear").onclick = async () => {
  if (confirm("Remove all images from this browser?")) { await clearImages(); await reload(); }
};
$("remove").onclick = async () => { await removeImage(selected); await reload(); };
$("download").onclick = () => download(current().name, current().url);
$("export").onclick = exportReport;
$("overlay").onchange = () => drawDetail(current());
$("render").onchange = async () => { await finishRender($("render").files[0]); $("render").value = ""; };
$("subject").value = saved.subject ?? "";
$("subject").oninput = () => { saved.subject = $("subject").value; save(); showPrompt(); };
$("promptkind").onchange = showPrompt;
$("copy").onclick = () => copy($("prompt").textContent.split("\n")[0], $("copy"));
$("copyneg").onclick = () =>
  copy(targets.find((t) => t.key === $("promptkind").value).negative, $("copyneg"));
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  addFiles(event.dataTransfer.files);
});

async function start() {
  for (const name of PRESETS) {
    defaults[name] = await (await fetch(`specs/${name}.toml`)).text();
    $("preset").append(new Option(name, name));
  }
  choosePreset(PRESETS.includes(saved.preset) ? saved.preset : PRESETS[0]);
  $("reset").disabled = false;
  await reload();
  const py = await loadPyodide({ indexURL: "/apps/shared/pyodide/" });
  await py.loadPackage(["numpy", "pillow"]);
  py.unpackArchive(await (await fetch("python.zip")).arrayBuffer(), "zip");
  bridge = py.pyimport("bridge");
  targets = JSON.parse(bridge.targets());
  for (const id of ["finishkind", "promptkind"]) {
    for (const t of targets) $(id).append(new Option(t.key, t.key));
    $(id).value = "64x64";
  }
  showPrompt();
  for (const id of ["samples", "render", "copy", "copyneg"]) $(id).disabled = false;
  $("render").parentElement.removeAttribute("aria-disabled");
  if (!saved.seeded) {
    await addSamples();
    saved.seeded = true;
    save();
  }
  await reload();
}

start().catch((error) => status(`Could not start: ${error.message}`));
