import { PAPER_SIZES, calculateLeafArea, largestComponent, orderCorners, perspectiveTransform, polygonArea, transformPoint } from "./measurement.js";
import { buildRecord, createHistoryStore, exportCsv, formatArea, groupScans, nextSequence } from "./history.js?v=scan-4";

const $ = id => document.getElementById(id);
const elements = {
  paperSize: $("paper-size"), customSize: $("custom-size"), paperWidth: $("paper-width"), paperHeight: $("paper-height"),
  analysisCard: $("analysis-card"), paperStatus: $("paper-status"), photoCanvas: $("photo-canvas"),
  manualCorners: $("manual-corners"), measureButton: $("measure-button"), cornerInstruction: $("corner-instruction"),
  sensitivity: $("sensitivity"), resultCard: $("result-card"), areaValue: $("area-value"), coverageValue: $("coverage-value"),
  resultCanvas: $("result-canvas"), qualityTitle: $("quality-title"), qualityCopy: $("quality-copy"), saveStatus: $("save-status"),
  resultSequence: $("result-sequence"), installPanel: $("install-panel"), installButton: $("install-button"),
  installHelp: $("install-help"), shareButton: $("share-button"), shareStatus: $("share-status")
};
const state = { image:null,imageData:null,corners:[],manualMode:false,paperConfidence:0,measurement:null,scanId:null,createdAt:null };
const store = createHistoryStore();
const SESSION_KEY = "leaf-area-current-session-v1";
const SETTINGS_KEY = "leaf-area-paper-settings-v1";
const screens = ["home","camera","review","result","history"];
let records=[], historyError="", currentScreen="home", scanScreen="home", stream=null, cameraRequest=0, loading=false, saving=false, previewUrls=[];
let session=readLocal(SESSION_KEY);
if (!session || typeof session.id!=="string" || !session.startedAt) session=null;
else session.lastSequence=Number(session.lastSequence)||0;
let deferredInstallPrompt=null;
let flashTimer;
const id = () => globalThis.crypto?.randomUUID?.() || Date.now().toString(36)+"-"+Math.random().toString(36).slice(2);
function readLocal(key) { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } }
function writeLocal(key,value) { try { if (value===null) localStorage.removeItem(key); else localStorage.setItem(key,JSON.stringify(value)); } catch {} }
function persistSession() { writeLocal(SESSION_KEY,session); }
function ensureSession() { if (!session) { session={id:id(), startedAt:new Date().toISOString(),lastSequence:0};persistSession(); } return session; }

function showScreen(name) {
  if (name!=="camera") stopCamera();
  if (name!=="history") scanScreen=name;
  currentScreen=name;
  for (const screen of screens) $("screen-"+screen).hidden=screen!==name;
  for (const [nav,on] of [[$("nav-scan"),name!=="history"],[$("nav-history"),name==="history"]]) {
    if (on) nav.setAttribute("aria-current","page"); else nav.removeAttribute("aria-current");
  }
  if (name==="camera") $("camera-paper-slot").append($("paper-card"));
  if (name==="review") { $("review-paper-slot").append($("paper-card")); updateReviewPaper(); }
  if (name==="home" || name==="camera") updateSessionUi();
  window.scrollTo({top:0,behavior:"instant"});
}
function updateSessionUi() {
  const activeCount=session?records.filter(s=>s.sessionId===session.id).length:0;
  const sequence=session?nextSequence(records,session.id,session.lastSequence):1;
  $("home-session").hidden=!session;
  $("home-session").textContent=session?`${activeCount} saved in your active session`:"";
  $("start-scan-label").textContent=state.image?"Continue current scan":session?"Continue session":"Scan a leaf";
  $("camera-sequence").textContent="SCAN "+String(sequence).padStart(2,"0");
  $("camera-session").textContent=activeCount?`${activeCount} leaf${activeCount===1?"":"s"} saved in this session`:"New session · scan leaves one by one";
  $("home-history-count").textContent=historyError?"View your saved scans and areas.":records.length?`${records.length} saved leaf${records.length===1?"":"s"}`:"View your saved scans and areas.";
}

function saveSettings() {
  writeLocal(SETTINGS_KEY,{paper:elements.paperSize.value,width:elements.paperWidth.value,height:elements.paperHeight.value,sensitivity:elements.sensitivity.value});
}
const savedSettings=readLocal(SETTINGS_KEY);
if (savedSettings) {
  if (["a4","letter","custom"].includes(savedSettings.paper)) elements.paperSize.value=savedSettings.paper;
  if (savedSettings.width) elements.paperWidth.value=savedSettings.width;
  if (savedSettings.height) elements.paperHeight.value=savedSettings.height;
  if (savedSettings.sensitivity) elements.sensitivity.value=savedSettings.sensitivity;
}
elements.customSize.hidden=elements.paperSize.value!=="custom";
function updateReviewPaper() {
  try { const paper=getPaperDimensions(); $("review-paper").textContent=`${paper.label} · ${paper.widthMm} × ${paper.heightMm} mm`; }
  catch(error) { $("review-paper").textContent=error.message; }
}
function changedSettings() {
  saveSettings();if(currentScreen==="review"){state.measurement=null;updateReviewPaper();}
}
elements.paperSize.addEventListener("change",()=>{ elements.customSize.hidden=elements.paperSize.value!=="custom"; changedSettings(); });
for (const e of [elements.paperWidth,elements.paperHeight,elements.sensitivity]) e.addEventListener("change",changedSettings);
function setCameraStatus(message,error=false) {
  $("camera-status").textContent=message;
  $("camera-status").classList.toggle("error",error);
}
function stopCamera() {
  cameraRequest++;
  if (stream) stream.getTracks().forEach(t=>t.stop());
  stream=null;
  $("camera-preview").srcObject=null;
  $("camera-preview").hidden=true;
  $("camera-placeholder").hidden=false;
  $("viewfinder").hidden=true;
  $("camera-live").hidden=true;
  $("enable-camera").disabled=false;
}
async function startCamera() {
  if (currentScreen!=="camera" || stream || loading) return;
  if (!navigator.mediaDevices?.getUserMedia) { setCameraStatus("Use the shutter to open your device camera, or Upload an existing photo."); return; }
  const request=++cameraRequest;
  $("enable-camera").disabled=true;
  setCameraStatus("Opening camera…");
  try {
    const feed=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:"environment"},width:{ideal:1600},height:{ideal:1200}}});
    if (currentScreen!=="camera" || request!==cameraRequest) { feed.getTracks().forEach(t=>t.stop());return; }
    stream=feed;
    const video=$("camera-preview");
    video.srcObject=feed;
    video.hidden=false;
    $("camera-placeholder").hidden=true;
    $("viewfinder").hidden=false;
    $("camera-live").hidden=false;
    await video.play();
    setCameraStatus("Keep the entire sheet inside the frame. Tap the shutter when ready.");
  } catch (error) {
    if (request===cameraRequest) {
      stopCamera();
      setCameraStatus("Live preview unavailable. Use the shutter to open your device camera, or Upload a photo.");
    }
  } finally { if (request===cameraRequest) $("enable-camera").disabled=false; }
}
function resetScan() {
  state.image=null;state.imageData=null;state.corners=[];state.manualMode=false;state.paperConfidence=0;
  state.measurement=null;state.scanId=null;state.createdAt=null;
  elements.cornerInstruction.hidden=true;elements.manualCorners.textContent="Set corners manually";
  elements.measureButton.disabled=true;
  elements.analysisCard.querySelector(".advanced-settings").open=false;$("review-paper-settings").open=false;
  elements.saveStatus.classList.remove("error");
  elements.photoCanvas.width=1;elements.photoCanvas.height=1;
  elements.resultCanvas.width=1;elements.resultCanvas.height=1;
}
function beginScan() {
  if (saving || loading) return;
  if (state.image) { showScreen(state.measurement?"result":"review");return; }
  ensureSession(); showScreen("camera"); startCamera();
}
function retake() {
  if (saving || loading) return;
  resetScan(); showScreen("camera"); startCamera();
}
function finishSession() {
  if (saving || loading) return;
  resetScan();session=null;persistSession();scanScreen="home";showHistory();
}
function validatePaper() {
  try { getPaperDimensions(); return true; } catch(error) { setCameraStatus(error.message,true);return false; }
}
function canvasToBlob(canvas,quality=.88) {
  return new Promise((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(new Error("Could not prepare the photo.")),"image/jpeg",quality));
}
async function processPhoto(file) {
  if (loading || !file || currentScreen!=="camera" || !validatePaper()) return;
  loading=true;
  $("capture-photo").disabled=true;$("pick-photo").disabled=true;$("enable-camera").disabled=true;
  setCameraStatus("Analyzing photo…");
  stopCamera();
  try {
    resetScan(); ensureSession(); state.scanId=id();state.createdAt=new Date().toISOString();
    state.image=await loadScaledImage(file,1600);
    const context=elements.photoCanvas.getContext("2d",{willReadFrequently:true});
    elements.photoCanvas.width=state.image.width;elements.photoCanvas.height=state.image.height;
    context.drawImage(state.image,0,0);state.imageData=context.getImageData(0,0,state.image.width,state.image.height);
    const paper=getPaperDimensions();
    $("review-paper").textContent=`${paper.label} · ${paper.widthMm} × ${paper.heightMm} mm`;
    setStatus("Finding the four paper corners…");
    showScreen("review");
    detectAndDrawPaper();
  } catch(error) {
    resetScan();showScreen("camera");setCameraStatus(error.message||"This photo could not be opened. Try another.",true);
  } finally {
    loading=false;$("capture-photo").disabled=false;$("pick-photo").disabled=false;$("enable-camera").disabled=false;
  }
}
$("start-scan").addEventListener("click",beginScan);
$("empty-scan").addEventListener("click",beginScan);
$("home-button").addEventListener("click",()=>{ if(!saving&&!loading)showScreen("home"); });
$("camera-back").addEventListener("click",()=>{ if(!saving&&!loading)showScreen("home"); });
$("review-back").addEventListener("click",retake);
$("result-back").addEventListener("click",()=>{ if(!saving) showScreen("review"); });
$("finish-camera").addEventListener("click",finishSession);
$("nav-scan").addEventListener("click",()=>{
  if(saving||loading)return;
  if(currentScreen==="history") { showScreen(scanScreen); if(scanScreen==="camera")startCamera(); }
  else if(currentScreen==="home")beginScan();
});
$("nav-history").addEventListener("click",()=>{ if(!saving&&!loading) showHistory(); });
$("home-history").addEventListener("click",showHistory);
$("enable-camera").addEventListener("click",()=>{ if(!stream)startCamera(); });
$("pick-photo").addEventListener("click",()=>{ if(!loading&&validatePaper())$("photo-input").click(); });
for (const input of [$("photo-input"),$("native-camera")]) input.addEventListener("change",event=>{
  const file=event.target.files?.[0];event.target.value="";
  if(file)processPhoto(file);
});
$("capture-photo").addEventListener("click",async()=>{
  if(loading||!validatePaper())return;
  const video=$("camera-preview");
  if(!stream||!video.videoWidth) { $("native-camera").click();return; }
  try {
    const canvas=document.createElement("canvas");
    canvas.width=video.videoWidth;canvas.height=video.videoHeight;
    canvas.getContext("2d").drawImage(video,0,0);
    await processPhoto(await canvasToBlob(canvas,.94));
  } catch { setCameraStatus("Could not capture the frame. Try using Upload instead.",true); }
});
window.addEventListener("pagehide",stopCamera);
document.addEventListener("visibilitychange",()=>{ if(document.hidden&&stream)stopCamera(); });

elements.manualCorners.addEventListener("click",()=>{
  state.manualMode=true;state.corners=[];state.paperConfidence=1;state.measurement=null;
  elements.cornerInstruction.hidden=false;elements.measureButton.disabled=true;
  elements.manualCorners.textContent="Reset corners";setStatus("Tap the top-left corner first.");drawPhoto();
});
elements.photoCanvas.addEventListener("pointerdown",event=>{
  if(!state.manualMode||!state.image||state.corners.length>=4)return;
  const rect=elements.photoCanvas.getBoundingClientRect();
  state.corners.push({x:(event.clientX-rect.left)*elements.photoCanvas.width/rect.width,y:(event.clientY-rect.top)*elements.photoCanvas.height/rect.height});
  const names=["top-right","bottom-right","bottom-left"];
  if(state.corners.length<4)setStatus(`Now tap the ${names[state.corners.length-1]} corner.`);
  else { state.manualMode=false;elements.measureButton.disabled=false;elements.cornerInstruction.hidden=true;elements.manualCorners.textContent="Set corners manually";setStatus("Manual paper outline is ready."); }
  drawPhoto();
});
elements.measureButton.addEventListener("click",()=>{
  if(state.corners.length!==4){setStatus("Set all four paper corners before measuring.",true);return;}
  elements.measureButton.disabled=true;state.measurement=null;
  setStatus("Measuring leaf…");
  requestAnimationFrame(()=>{try{measureLeaf();}catch(error){setStatus(error.message||"The leaf could not be measured.",true);}finally{elements.measureButton.disabled=false;}});
});
$("adjust-button").addEventListener("click",()=>{ showScreen("review");elements.analysisCard.querySelector(".advanced-settings").open=true; });

function saveError(error) {
  if(error?.name==="QuotaExceededError")return "Device storage is full. Your scan is still here. Free some space and try again.";
  return "Could not save on this device. Your scan is still here. Check device storage and try again.";
}
async function saveScan(next) {
  if(saving || !state.measurement || !state.image || !session)return;
  saving=true;
  $("save-next").disabled=true;$("save-finish").disabled=true;$("adjust-button").disabled=true;
  elements.saveStatus.classList.remove("error");elements.saveStatus.textContent="Saving scan…";
  try {
    // Persist the downscaled source photo and the reviewed overlay together in one IDB transaction.
    const [photo,mask]=await Promise.all([canvasToBlob(state.image,.89),canvasToBlob(elements.resultCanvas,.9)]);
    const sequence=nextSequence(records,session.id,session.lastSequence);
    const record=buildRecord({id:state.scanId,session,sequence,createdAt:state.createdAt,measurement:state.measurement,photo,mask});
    await store.put(record);
    records=[...records.filter(r=>r.id!==record.id),record];session.lastSequence=sequence;persistSession();
    historyError="";
    resetScan();updateSessionUi();
    // Request durable storage only after user has made their first intentional save. The app
    // still works when browsers deny the request; deletion by the user always remains possible.
    navigator.storage?.persist?.().catch(()=>{});
    if(next) {
      showScreen("camera");
      setCameraStatus("Place the next leaf on the same sheet.");
      const sessionCount=records.filter(s=>s.sessionId===session.id).length;
      $("camera-session").textContent=`✓ Leaf ${String(sequence).padStart(2,"0")} saved · ${sessionCount} in this session`;
      $("camera-session").classList.remove("saved-pulse");void $("camera-session").offsetWidth;$("camera-session").classList.add("saved-pulse");
      // Keep the success message long enough to read while the next camera opens.
      saving=false;startCamera();
    } else {
      session=null;persistSession();scanScreen="home";showHistory(true);
    }
  } catch(error) {
    elements.saveStatus.textContent=saveError(error);elements.saveStatus.classList.add("error");
  } finally {
    saving=false;$("save-next").disabled=false;$("save-finish").disabled=false;$("adjust-button").disabled=false;
  }
}
$("save-next").addEventListener("click",()=>saveScan(true));
$("save-finish").addEventListener("click",()=>saveScan(false));

const dateTime = value => new Intl.DateTimeFormat(undefined,{dateStyle:"medium",timeStyle:"short"}).format(new Date(value));
const clockTime = value => new Intl.DateTimeFormat(undefined,{hour:"numeric",minute:"2-digit"}).format(new Date(value));
function node(tag,cls,text) { const el=document.createElement(tag);if(cls)el.className=cls;if(text!==undefined)el.textContent=text;return el; }
function imageUrl(blob) { const url=URL.createObjectURL(blob);previewUrls.push(url);return url; }
function drawHistory() {
  for(const url of previewUrls)URL.revokeObjectURL(url);previewUrls=[];
  const list=$("history-list");list.replaceChildren();
  const groups=groupScans(records);
  $("history-summary").hidden=!records.length;
  $("history-empty").hidden=Boolean(records.length||historyError);
  $("history-total").textContent=String(records.length);$("history-session-total").textContent=String(groups.length);
  $("history-status").textContent=historyError;
  for(const group of groups) {
    const panel=node("section","session-card");
    const heading=node("div","session-heading");
    const title=node("div");
    title.append(node("h2","",group.id===session?.id?"Active session":dateTime(group.startedAt)),node("p","",group.id===session?.id?dateTime(group.startedAt):`${group.scans.length} saved leaf${group.scans.length===1?"":"s"}`));
    const meta=node("div","session-total");meta.append(node("strong","",formatArea(group.totalArea)+" cm²"),node("small","","Total area"));
    heading.append(title,meta);panel.append(heading);
    for(const scan of group.scans) {
      const expand=node("details","scan-row");
      const summary=node("summary","scan-summary");
      const thumb=node("img","scan-thumb");thumb.src=imageUrl(scan.photo);thumb.alt="Leaf photo";thumb.loading="lazy";
      const info=node("div","scan-info");info.append(node("strong","",`Leaf ${String(scan.sequence).padStart(2,"0")}`),node("small","",clockTime(scan.createdAt)));
      const amount=node("strong","scan-area",formatArea(scan.areaCm2)+" cm²");
      const arrow=node("span","scan-chevron","⌄");arrow.setAttribute("aria-hidden","true");
      summary.append(thumb,info,amount,arrow);expand.append(summary);
      const details=node("div","scan-detail");
      const photos=node("div","scan-photos");
      for(const [blob,label] of [[scan.photo,"Captured photo"],[scan.mask,"Measurement overlay"]]) {
        const figure=node("figure");const img=node("img");img.alt=label;img.loading="lazy";img.src=imageUrl(blob);
        figure.append(img,node("figcaption","",label));photos.append(figure);
      }
      details.append(photos,node("p","scan-meta",`${scan.paperLabel} · ${scan.paperWidthMm} × ${scan.paperHeightMm} mm · ${scan.coverage.toFixed(2)}% coverage`));
      const actions=node("div","detail-actions");
      const download=node("a","secondary-button","Photo");download.href=imageUrl(scan.photo);download.download=`leaf-${scan.id}.jpg`;
      const overlay=node("a","secondary-button","Overlay");overlay.href=imageUrl(scan.mask);overlay.download=`leaf-${scan.id}-overlay.jpg`;
      const remove=node("button","delete-button","Delete");remove.type="button";
      remove.addEventListener("click",async()=>{
        if(!confirm("Delete this saved leaf photo and measurement?"))return;
        remove.disabled=true;
        try { await store.remove(scan.id);records=records.filter(s=>s.id!==scan.id);drawHistory();updateSessionUi(); }
        catch{ $("history-status").textContent="Could not delete the scan. Please try again.";remove.disabled=false;}
      });
      actions.append(download,overlay,remove);details.append(actions);expand.append(details);panel.append(expand);
    }
    list.append(panel);
  }
}
async function refreshHistory() {
  try { records=await store.list();historyError=""; }
  catch { historyError="Saved scans could not be opened. Device storage may be disabled. You can still measure leaves, but saving may not work."; }
  updateSessionUi();if(currentScreen==="history")drawHistory();
}
function showHistory(saved=false) {
  showScreen("history");drawHistory();refreshHistory();
  if(saved) {
    clearTimeout(flashTimer);
    const flash=$("save-flash");flash.hidden=false;flash.classList.remove("saved-pulse");void flash.offsetWidth;flash.classList.add("saved-pulse");
    $("save-flash-text").textContent="Session saved";
    flashTimer=setTimeout(()=>{flash.hidden=true;},5000);
  }
}
$("export-csv").addEventListener("click",()=>{
  if(!records.length)return;
  const url=URL.createObjectURL(new Blob([exportCsv(records)],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");a.href=url;a.download=`leaf-area-${new Date().toISOString().slice(0,10)}.csv`;document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
});

elements.installButton.addEventListener("click",async()=>{
  if(!deferredInstallPrompt)return;
  deferredInstallPrompt.prompt();const choice=await deferredInstallPrompt.userChoice;deferredInstallPrompt=null;elements.installButton.hidden=true;
  elements.installHelp.textContent=choice.outcome==="accepted"?"Leaf Area was added to your device.":"You can install later from your browser menu.";
});
elements.shareButton.addEventListener("click",async()=>{
  const shareData={title:"Leaf Area Camera",text:"Measure leaves with a photo and known paper size.",url:window.location.href};
  try { if(navigator.share){await navigator.share(shareData);elements.shareStatus.textContent="Share options opened.";}else{await navigator.clipboard.writeText(window.location.href);elements.shareStatus.textContent="App link copied.";} }
  catch(error){if(error.name!=="AbortError")elements.shareStatus.textContent="Use your browser address bar to copy the link.";}
});
function setupPwa() {
  const standalone=window.matchMedia("(display-mode: standalone)").matches||window.navigator.standalone===true;
  if(!standalone) {
    elements.installPanel.hidden=false;
    if(/iphone|ipad|ipod/i.test(navigator.userAgent))elements.installHelp.textContent="In Safari, tap Share, then choose “Add to Home Screen.”";
  }
  window.addEventListener("beforeinstallprompt",event=>{
    event.preventDefault();deferredInstallPrompt=event;elements.installPanel.hidden=false;elements.installButton.hidden=false;
    elements.installHelp.textContent="Install Leaf Area for quick access and offline use.";
  });
  window.addEventListener("appinstalled",()=>{elements.installPanel.hidden=true;deferredInstallPrompt=null;});
  if("serviceWorker" in navigator)window.addEventListener("load",()=>navigator.serviceWorker.register("./service-worker.js").catch(()=>{}));
}
setupPwa();updateSessionUi();refreshHistory();

function getPaperDimensions() {
  if (elements.paperSize.value !== "custom") return PAPER_SIZES[elements.paperSize.value];
  const widthMm = Number(elements.paperWidth.value);
  const heightMm = Number(elements.paperHeight.value);
  if (!Number.isFinite(widthMm) || !Number.isFinite(heightMm) || widthMm < 50 || heightMm < 50 || widthMm > 1000 || heightMm > 1000) {
    throw new Error("Enter paper dimensions between 50 and 1,000 mm.");
  }
  return { widthMm, heightMm, label: "Custom" };
}

async function loadScaledImage(file, maxDimension) {
  let source;
  if ("createImageBitmap" in window) {
    source = await createImageBitmap(file, { imageOrientation: "from-image" });
  } else {
    source = await loadImageElement(file);
  }
  const scale = Math.min(1, maxDimension / Math.max(source.width, source.height));
  const width = Math.round(source.width * scale);
  const height = Math.round(source.height * scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(source, 0, 0, width, height);
  source.close?.();
  return canvas;
}

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
    image.onerror = () => { URL.revokeObjectURL(url); reject(new Error("This photo could not be opened.")); };
    image.src = url;
  });
}

function detectAndDrawPaper() {
  const detected = detectPaper(state.imageData, state.image.width, state.image.height);
  if (detected) {
    state.corners = detected.corners;
    state.paperConfidence = detected.confidence;
    elements.measureButton.disabled = false;
    setStatus(detected.confidence > 0.55 ? "Paper found. Check that the outline follows all four edges." : "Paper found with low confidence. Check the outline carefully.");
  } else {
    state.corners = [];
    state.paperConfidence = 0;
    elements.measureButton.disabled = true;
    setStatus("Paper outline was not clear. Set the corners manually.", true);
  }
  drawPhoto();
}

function detectPaper(imageData, width, height) {
  const maxSide = 360;
  const scale = Math.min(1, maxSide / Math.max(width, height));
  const smallWidth = Math.max(1, Math.round(width * scale));
  const smallHeight = Math.max(1, Math.round(height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = smallWidth;
  canvas.height = smallHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const source = document.createElement("canvas");
  source.width = width;
  source.height = height;
  source.getContext("2d").putImageData(imageData, 0, 0);
  context.drawImage(source, 0, 0, smallWidth, smallHeight);
  const pixels = context.getImageData(0, 0, smallWidth, smallHeight).data;
  const paperMask = new Uint8Array(smallWidth * smallHeight);

  for (let i = 0; i < paperMask.length; i += 1) {
    const r = pixels[i * 4];
    const g = pixels[i * 4 + 1];
    const b = pixels[i * 4 + 2];
    const brightness = (r + g + b) / 3;
    const chroma = Math.max(r, g, b) - Math.min(r, g, b);
    paperMask[i] = brightness > 150 && chroma < 62 ? 1 : 0;
  }

  const component = largestComponent(paperMask, smallWidth, smallHeight);
  if (component.count < smallWidth * smallHeight * 0.08) return null;
  const points = [];
  for (let i = 0; i < component.mask.length; i += 1) {
    if (component.mask[i]) points.push({ x: i % smallWidth, y: Math.floor(i / smallWidth) });
  }
  const smallCorners = orderCorners(points);
  const corners = smallCorners.map((point) => ({ x: point.x / scale, y: point.y / scale }));
  const ratio = polygonArea(corners) / (width * height);
  if (ratio < 0.07) return null;
  const touches = smallCorners.filter((point) => point.x < 2 || point.y < 2 || point.x > smallWidth - 3 || point.y > smallHeight - 3).length;
  const confidence = Math.max(0.15, Math.min(0.95, ratio * 1.8 - touches * 0.12));
  return { corners, confidence };
}

function drawPhoto() {
  const context = elements.photoCanvas.getContext("2d");
  context.clearRect(0, 0, elements.photoCanvas.width, elements.photoCanvas.height);
  context.drawImage(state.image, 0, 0);
  if (!state.corners.length) return;
  const radius = Math.max(10, Math.min(elements.photoCanvas.width, elements.photoCanvas.height) * 0.012);
  context.save();
  context.lineWidth = Math.max(5, radius * 0.45);
  context.strokeStyle = "#b8ef65";
  context.fillStyle = "#173f2a";
  context.lineJoin = "round";
  context.beginPath();
  context.moveTo(state.corners[0].x, state.corners[0].y);
  for (let i = 1; i < state.corners.length; i += 1) context.lineTo(state.corners[i].x, state.corners[i].y);
  if (state.corners.length === 4) context.closePath();
  context.stroke();
  state.corners.forEach((point, index) => {
    context.beginPath();
    context.arc(point.x, point.y, radius, 0, Math.PI * 2);
    context.fill();
    context.fillStyle = "#fff";
    context.font = `700 ${Math.round(radius * 1.05)}px system-ui`;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(String(index + 1), point.x, point.y);
    context.fillStyle = "#173f2a";
  });
  context.restore();
}

function measureLeaf() {
  const paper = getPaperDimensions();
  const horizontalEdge = (distance(state.corners[0], state.corners[1]) + distance(state.corners[3], state.corners[2])) / 2;
  const verticalEdge = (distance(state.corners[0], state.corners[3]) + distance(state.corners[1], state.corners[2])) / 2;
  const longSideMm = Math.max(paper.widthMm, paper.heightMm);
  const shortSideMm = Math.min(paper.widthMm, paper.heightMm);
  const paperWidthMm = horizontalEdge >= verticalEdge ? longSideMm : shortSideMm;
  const paperHeightMm = horizontalEdge >= verticalEdge ? shortSideMm : longSideMm;
  const shortSide = 620;
  const warpWidth = paperWidthMm <= paperHeightMm ? shortSide : Math.round(shortSide * paperWidthMm / paperHeightMm);
  const warpHeight = paperWidthMm <= paperHeightMm ? Math.round(shortSide * paperHeightMm / paperWidthMm) : shortSide;
  const warped = warpPaper(state.imageData, state.corners, warpWidth, warpHeight);
  const segmented = segmentLeaf(warped, 100 - Number(elements.sensitivity.value));
  if (segmented.count < warpWidth * warpHeight * 0.0005) {
    throw new Error("No clear leaf was found. Check the paper outline or increase sensitivity.");
  }
  const area = calculateLeafArea(segmented.count, warpWidth, warpHeight, paperWidthMm, paperHeightMm);
  const coverage = 100 * segmented.count / (warpWidth * warpHeight);
  state.measurement = {
    areaCm2: area, coverage, paperLabel: paper.label, paperWidthMm: paper.widthMm, paperHeightMm: paper.heightMm,
    sensitivity: Number(elements.sensitivity.value), paperConfidence: state.paperConfidence
  };
  renderResult(warped, segmented.mask, area, coverage);
  setStatus("Measurement complete.");
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function warpPaper(source, corners, width, height) {
  const destination = [
    { x: 0, y: 0 }, { x: width - 1, y: 0 },
    { x: width - 1, y: height - 1 }, { x: 0, y: height - 1 }
  ];
  const inverse = perspectiveTransform(destination, corners);
  const output = new ImageData(width, height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const sourcePoint = transformPoint(inverse, x, y);
      const sx = Math.max(0, Math.min(source.width - 1, Math.round(sourcePoint.x)));
      const sy = Math.max(0, Math.min(source.height - 1, Math.round(sourcePoint.y)));
      const sourceIndex = (sy * source.width + sx) * 4;
      const targetIndex = (y * width + x) * 4;
      output.data[targetIndex] = source.data[sourceIndex];
      output.data[targetIndex + 1] = source.data[sourceIndex + 1];
      output.data[targetIndex + 2] = source.data[sourceIndex + 2];
      output.data[targetIndex + 3] = 255;
    }
  }
  return output;
}

function segmentLeaf(imageData, sensitivity) {
  const { width, height, data } = imageData;
  const samples = [[], [], []];
  const band = Math.max(4, Math.round(Math.min(width, height) * 0.035));
  for (let y = 0; y < height; y += Math.max(1, Math.round(height / 120))) {
    for (let x = 0; x < width; x += Math.max(1, Math.round(width / 120))) {
      if (x < band || x >= width - band || y < band || y >= height - band) {
        const index = (y * width + x) * 4;
        samples[0].push(data[index]); samples[1].push(data[index + 1]); samples[2].push(data[index + 2]);
      }
    }
  }
  const background = samples.map((channel) => median(channel));
  const mask = new Uint8Array(width * height);
  const inset = Math.max(3, Math.round(Math.min(width, height) * 0.012));

  for (let y = inset; y < height - inset; y += 1) {
    for (let x = inset; x < width - inset; x += 1) {
      const pixel = y * width + x;
      const index = pixel * 4;
      const r = data[index]; const g = data[index + 1]; const b = data[index + 2];
      const distance = Math.hypot(r - background[0], g - background[1], b - background[2]);
      const chroma = Math.max(r, g, b) - Math.min(r, g, b);
      const darker = (background[0] + background[1] + background[2] - r - g - b) / 3;
      const score = distance + chroma * 0.35 + Math.max(0, darker) * 0.22;
      if (score > sensitivity) mask[pixel] = 1;
    }
  }
  return largestComponent(mask, width, height);
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? 255;
}

function renderResult(imageData, mask, area, coverage) {
  const output = new ImageData(new Uint8ClampedArray(imageData.data), imageData.width, imageData.height);
  for (let i = 0; i < mask.length; i += 1) {
    if (!mask[i]) continue;
    const index = i * 4;
    output.data[index] = Math.round(output.data[index] * 0.38 + 68 * 0.62);
    output.data[index + 1] = Math.round(output.data[index + 1] * 0.38 + 204 * 0.62);
    output.data[index + 2] = Math.round(output.data[index + 2] * 0.38 + 105 * 0.62);
  }
  elements.resultCanvas.width = imageData.width;
  elements.resultCanvas.height = imageData.height;
  elements.resultCanvas.getContext("2d").putImageData(output, 0, 0);
  elements.areaValue.textContent = formatArea(area);
  elements.coverageValue.textContent = `${coverage.toFixed(2)}% of the paper area`;

  if (state.paperConfidence < 0.55) {
    elements.qualityTitle.textContent = "Check the paper outline";
    elements.qualityCopy.textContent = "The automatic outline had low confidence. Use manual corners if the green overlay looks wrong.";
  } else if (coverage > 60) {
    elements.qualityTitle.textContent = "Unusually large detection";
    elements.qualityCopy.textContent = "Part of the background or a shadow may be included. Try lowering sensitivity.";
  } else {
    elements.qualityTitle.textContent = "Review the green overlay";
    elements.qualityCopy.textContent = "Only the leaf should be highlighted. Adjust sensitivity if needed.";
  }
  elements.saveStatus.textContent = "Review the overlay before saving this leaf.";
  elements.saveStatus.classList.remove("error");
  elements.resultSequence.textContent = `SCAN ${String(nextSequence(records, session.id, session.lastSequence)).padStart(2,"0")}`;
  showScreen("result");
}

function setStatus(message, error = false) {
  elements.paperStatus.textContent = message;
  elements.paperStatus.style.color = error ? "#a13c2f" : "";
}
