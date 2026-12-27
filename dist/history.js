// Device-local scan history. Never stores or transmits identifying account data.
export const DB_NAME = "leaf-area-camera-history-v1";
export const STORE = "scans";

export function formatArea(area) {
  return Number(area) < 10 ? Number(area).toFixed(2) : Number(area).toFixed(1);
}
export function groupScans(scans) {
  const bySession = new Map();
  for (const scan of scans) {
    if (!bySession.has(scan.sessionId)) {
      bySession.set(scan.sessionId, { id: scan.sessionId, startedAt: scan.sessionStartedAt || scan.createdAt, scans: [] });
    }
    bySession.get(scan.sessionId).scans.push(scan);
  }
  return [...bySession.values()].map(group => {
    group.scans.sort((a,b)=>a.sequence-b.sequence || a.createdAt.localeCompare(b.createdAt));
    group.totalArea = group.scans.reduce((sum, scan)=>sum + scan.areaCm2, 0);
    return group;
  }).sort((a,b)=>b.startedAt.localeCompare(a.startedAt));
}
export function nextSequence(scans, session, lastSequence = 0) {
  return 1 + scans.filter(s=>s.sessionId===session).reduce((max,s)=>Math.max(max,s.sequence),lastSequence);
}
export function buildRecord({id, session, sequence, createdAt, measurement, photo, mask}) {
  if (!id || !session?.id || !Number.isInteger(sequence) || sequence < 1 ||
      !Number.isFinite(measurement.areaCm2) || measurement.areaCm2 <= 0 ||
      !Number.isFinite(measurement.coverage) || !photo?.size || !mask?.size) throw new Error("A complete measurement and both images are needed to save.");
  return { id, sessionId: session.id, sessionStartedAt: session.startedAt, sequence, createdAt,
    areaCm2: measurement.areaCm2, coverage: measurement.coverage, paperLabel: measurement.paperLabel,
    paperWidthMm: measurement.paperWidthMm, paperHeightMm: measurement.paperHeightMm,
    sensitivity: measurement.sensitivity, paperConfidence: measurement.paperConfidence,
    photo, mask };
}
const csvCell = value => '"' + String(value ?? "").replaceAll('"','""') + '"';
export function exportCsv(scans) {
  const rows = [["session_id","session_started_at","scan_number","scan_id","measured_at","leaf_area_cm2","paper_coverage_pct","paper","paper_width_mm","paper_height_mm","sensitivity","paper_confidence"]];
  for (const group of groupScans(scans)) for (const s of group.scans) rows.push([
    s.sessionId,s.sessionStartedAt,s.sequence,s.id,s.createdAt,s.areaCm2.toFixed(4),s.coverage.toFixed(4),s.paperLabel,s.paperWidthMm,s.paperHeightMm,s.sensitivity,s.paperConfidence
  ]);
  return rows.map(row=>row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}
export function createHistoryStore(factory = globalThis.indexedDB) {
  let connection;
  function open() {
    if (!factory) return Promise.reject(new Error("Local device storage is unavailable."));
    if (!connection) connection = new Promise((resolve, reject) => {
      const request = factory.open(DB_NAME, 1);
      request.onupgradeneeded = () => request.result.createObjectStore(STORE,{ keyPath:"id" });
      request.onsuccess = () => { const db=request.result; db.onversionchange=()=>{ db.close(); connection=undefined; }; resolve(db); };
      request.onerror = () => reject(request.error || new Error("Could not open device storage."));
      request.onblocked = () => reject(new Error("Close other Leaf Area tabs and try again."));
    }).catch(error=>{ connection=undefined; throw error; });
    return connection;
  }
  async function transaction(mode, fn) {
    const db = await open();
    return new Promise((resolve,reject)=>{
      const tx=db.transaction(STORE,mode);
      let result;
      tx.oncomplete=()=>resolve(result);
      tx.onabort=()=>reject(tx.error || new Error("Local device storage transaction was interrupted."));
      tx.onerror=()=>reject(tx.error || new Error("Could not use device storage."));
      try {
        const request=fn(tx.objectStore(STORE));
        request.onsuccess=()=>{ result=request.result; };
        request.onerror=()=>reject(request.error || new Error("Could not use device storage."));
      } catch (error) { tx.abort(); reject(error); }
    });
  }
  return {
    list:()=>transaction("readonly", store=>store.getAll()),
    put:record=>transaction("readwrite", store=>store.put(record)),
    remove:id=>transaction("readwrite", store=>store.delete(id))
  };
}
