import test from "node:test";
import assert from "node:assert/strict";
import { buildRecord, groupScans, nextSequence, exportCsv, formatArea, createHistoryStore } from "../dist/history.js";
import { readFileSync } from "node:fs";
const session={id:"one",startedAt:"2026-12-27T05:00:00.000Z"};
const blob=new Blob(["image"],{type:"image/jpeg"});
function scan(id,sequence,area,sessionOverride=session) {
  return buildRecord({id,session:sessionOverride,sequence,createdAt:sessionOverride.startedAt,measurement:{areaCm2:area,coverage:10,paperLabel:"A4",paperWidthMm:210,paperHeightMm:297,sensitivity:52,paperConfidence:.9},photo:blob,mask:blob});
}
test("keeps each photo and mask together with its measurement",()=>{
  const s=scan("a",1,5.01);
  assert.equal(s.photo,blob);assert.equal(s.mask,blob);assert.equal(s.areaCm2,5.01);assert.equal(s.sessionId,"one");
  assert.equal(s.paperWidthMm,210);
});
test("groups scans by session, keeps order and sums areas",()=>{
  const later={id:"two",startedAt:"2026-12-27T06:00:00.000Z"};
  const groups=groupScans([scan("b",2,8.25),scan("c",1,2,later),scan("a",1,5.01)]);
  assert.equal(groups.length,2);assert.equal(groups[0].id,"two");assert.deepEqual(groups[1].scans.map(s=>s.id),["a","b"]);
  assert.ok(Math.abs(groups[1].totalArea-13.26)<1e-8);
});
test("session numbers do not repeat after a scan is removed or across sessions",()=>{
  assert.equal(nextSequence([scan("a",1,9),scan("c",3,2)],"one"),4);
  assert.equal(nextSequence([scan("a",1,9)],"one",3),4);
  assert.equal(nextSequence([scan("a",1,9)],"another"),1);
});
test("incomplete scan cannot be marked saved",()=>{
  assert.throws(()=>buildRecord({session,sequence:1,measurement:{areaCm2:1}}),/complete measurement/);
});
test("CSV retains measured precision, session and physical dimensions",()=>{
  const csv=exportCsv([scan("abc",1,12.34567)]);
  assert.match(csv,/"leaf_area_cm2"/);assert.match(csv,/"12.3457"/);assert.match(csv,/"one"/);assert.match(csv,/"210","297"/);
  assert.equal(formatArea(9.1234),"9.12");assert.equal(formatArea(10.1234),"10.1");
});
test("missing IndexedDB produces an explicit storage error",async()=>{
  const store=createHistoryStore(null);
  await assert.rejects(store.list(),/storage is unavailable/);
});
test("local history code is included in offline shell",()=>{
  const sw=readFileSync(new URL("../dist/service-worker.js",import.meta.url),"utf8");
  assert.match(sw,/history\.js/);
});

test("storage transaction preserves two scans, reloads through a new connection, and deletes only one",async()=>{
  // Model IndexedDB's asynchronous request and transaction completion semantics.
  const entries=new Map();
  const factory={open(){
    const request={};
    setTimeout(()=>{
      request.result={transaction(){
        const tx={objectStore(){
          function run(fn) {
            const req={};
            setTimeout(()=>{ req.result=fn();req.onsuccess?.();tx.oncomplete?.(); },0);
            return req;
          }
          return {getAll:()=>run(()=>[...entries.values()]),put:entry=>run(()=>{entries.set(entry.id,entry);return entry.id;}),delete:key=>run(()=>entries.delete(key))};
        }};
        return tx;
      }};
      request.onsuccess?.();
    },0);
    return request;
  }};
  const first=createHistoryStore(factory);
  await first.put(scan("a",1,8.1));await first.put(scan("b",2,12.2));
  const reopened=createHistoryStore(factory);
  const saved=await reopened.list();
  assert.deepEqual(saved.map(s=>s.id),["a","b"]);assert.equal(saved[0].photo,blob);
  await reopened.remove("a");
  assert.deepEqual((await first.list()).map(s=>s.id),["b"]);
});

test("instructional diagram and matching versioned assets are available offline",()=>{
  const html=readFileSync(new URL("../dist/index.html",import.meta.url),"utf8");
  const sw=readFileSync(new URL("../dist/service-worker.js",import.meta.url),"utf8");
  const diagram=readFileSync(new URL("../dist/visuals/reference-sheet.svg",import.meta.url),"utf8");
  assert.match(diagram,/instructional overhead diagram/);
  assert.match(html,/visuals\/reference-sheet\.svg/);
  assert.match(sw,/visuals\/reference-sheet\.svg/);
  for(const file of ["styles.css","app.js"]) {
    const version=html.match(new RegExp(file.replace(".","\\.")+"\\?v=([^\"]+)"))?.[1];
    assert.ok(version);
    assert.ok(sw.includes(file+"?v="+version));
  }
});
