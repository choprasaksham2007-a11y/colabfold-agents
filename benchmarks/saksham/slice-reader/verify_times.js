// Independently reconstruct mirror pairs in integer picoseconds from the raw rows.
// Run with node verify_times.js after times.py.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const lines = name => fs.readFileSync(path.join(__dirname, name),'utf8').trim().split(/\r?\n/).slice(1);
const raw = lines('times.csv'), table = lines('times.txt');
assert.equal(raw.length,2304);
assert.equal(table.length,48);
const cases = new Set(), totals = {};
function median(data) {
  const sorted = [...data].sort((a,b) => a-b);
  return (sorted[sorted.length/2-1]+sorted[sorted.length/2])/2;
}
function matches(s,x) {
  assert.ok(Number.isFinite(x) && Math.abs(Number(s)-x)<=0.000500000001,[s,x].join(' '));
}
for (let i=0;i<raw.length;i+=192) {
  const samples = [], head = raw[i].split(',').slice(0,3);
  const label = [head[0],head[1],['plain','half','e4m3'][Number(head[2])]].join(' ');
  assert.ok(['12','13'].includes(head[0]) && ['200','400'].includes(head[1]) && /^[012]$/.test(head[2]));
  assert.ok(!cases.has(label)); cases.add(label);
  for (let j=0;j<24;j++) {
    const ps = [0,0,0,0], order = [];
    for (let k=0;k<8;k++) {
      const row = raw[i+8*j+k].split(',');
      assert.equal(row.length,9);
      assert.deepEqual(row.slice(0,3),head);
      const round = Number(j>=12), block = j%12;
      const arm = Number(row[6]);
      assert.deepEqual(row.slice(3,6).map(Number),[round,block,k]);
      assert.equal(Number(row[7]),(12+17*round+29*block)%200);
      assert.match(row[8],/^\d+\.\d{6}$/);
      const value = Number(row[8].replace('.',''));
      assert.ok(Number.isSafeInteger(value) && value>0 && value<1e12);
      if (k<4) {
        assert.equal(arm,([0,1,3,2][k]+block+round)%4);
        order.push(arm);
      } else assert.equal(arm,order[7-k]);
      ps[arm] += value;
    }
    assert.equal(new Set(order).size,4);
    samples.push(ps);
  }
  const comparisons = ['B/A','C/A','D/A','B/D'];
  for (const pair of comparisons) {
    const entry = table.filter(row => row.startsWith(label+' ') && row.split(' ')[7]===pair);
    assert.equal(entry.length,1);
    const fields = entry[0].split(' ');
    assert.equal(fields.length,14);
    for (let k=0;k<4;k++) matches(fields[3+k],median(samples.map(x => x[k]))/2e6);
    const [trial,ref] = pair.split('/').map(c=>'ABCD'.indexOf(c));
    const diffs = samples.map(x => 100*(x[trial]-x[ref])/x[ref]);
    matches(fields[8],median(diffs)); matches(fields[9],Math.min(...diffs)); matches(fields[10],Math.max(...diffs));
    const wins = diffs.filter(x => x<0).length;
    assert.equal(+fields[11],wins);
    const cycles = [median(diffs.slice(0,12)),median(diffs.slice(12))];
    matches(fields[12],cycles[0]); matches(fields[13],cycles[1]);
    const t=totals[pair]??={blocks:0, groups:0, cycles:0};
    t.blocks+=wins; t.groups+=Number(median(diffs)<0); t.cycles+=cycles.filter(x=>x<0).length;
  }
}
assert.equal(cases.size,12);
console.log('Lower elapsed time in blocks /288, groups /12 and separate cycles /24');
for (const [pair,t] of Object.entries(totals)) console.log(pair,t.blocks,t.groups,t.cycles);
