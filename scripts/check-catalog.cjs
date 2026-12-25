const fs = require('node:fs');
const assert = require('node:assert/strict');
global.window = {};
require('../catalog.js');
const { products } = window.LADOGA_CATALOG;
const html = fs.readFileSync(require('node:path').join(__dirname, '../index.html'), 'utf8');
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(new Set(ids).size, ids.length, 'Duplicate document IDs');
assert.equal(Object.keys(products).length, 106);
for (const [sku, p] of Object.entries(products)) {
  assert.equal(ids.filter(id => id === 'card-' + sku).length, 1, sku + ': one tile');
  assert.ok(ids.includes('slide-' + String(p.slide).padStart(2, '0')), sku + ': parent route');
  assert.ok(p.originalName, sku + ': original name');
  assert.ok(p.details['Описание']?.length, sku + ': description');
  assert.ok(Object.values(p.details).flat().every(t => typeof t === 'string' && t.trim()), sku + ': complete paragraphs');
  for (const key of ['figmaImage', 'image', 'detailImage', 'packagingImage', 'detailFallbackImage']) if (p[key]) assert.ok(fs.existsSync(require('node:path').join(__dirname,'..',p[key])), sku + ': image ' + key);
  if (p.giftPackaging) {
    assert.ok(p.detailImage, sku + ': packaged product photo');
    for (const specs of [p.specs, p.detailSpecs]) {
      assert.equal(specs[0], 'Подарочная упаковка', sku + ': packaging first');
      assert.equal(specs.filter(s => s === 'Подарочная упаковка').length, 1, sku + ': one packaging label');
    }
  }
}
for (const match of html.matchAll(/(?:src|href)="([^"#]+)"/g)) {
  const reference = match[1];
  if (/^(https?:|tel:|mailto:|data:)/.test(reference)) continue;
  const path = decodeURIComponent(reference.split(/[?#]/, 1)[0]);
  assert.ok(fs.existsSync(require('node:path').join(__dirname,'..',path)), 'Missing resource: ' + reference);
}
for (const match of html.matchAll(/data-fallback-image="([^"]+)"/g)) {
  assert.ok(fs.existsSync(require('node:path').join(__dirname,'..',match[1])), 'Missing fallback: ' + match[1]);
}
assert.deepEqual(Object.entries(products).filter(([_,p])=>p.slide===13).map(([sku])=>sku).sort(), ['УТ000030244','УТ000005402','УТ000006407','УТ000002492'].sort());
const imageManifestPath = require('node:path').join(__dirname, 'image-sources.json');
const imageSources = fs.existsSync(imageManifestPath) ? JSON.parse(fs.readFileSync(imageManifestPath, 'utf8')).images : [];
const moutonImage = products['УТ000006015'].figmaImage;
assert.ok((imageSources.find(row => row.asset === moutonImage)?.source || moutonImage).includes('mouton-rothschild'));
assert.equal(Object.keys(products['УТ000028939'].details).filter(x=>['О бренде','Это интересно'].includes(x)).length, 2);
console.log('PASS: 106 products, complete descriptions and original names; unique routes, local assets, Italian groups, Mouton photo and Epu sections.');
