// ================================================================
// Check the candidate test AOIs: ACI 2020 pixel counts per class (30 m).
// Paste the AOIS block printed by find_test_regions.py below, run, read the Console.
// A window is good when every class has a useful amount of pixels
// (rule of thumb: >= 20,000 pixels = 1,800 ha per class).
// ================================================================
var AOIS = {
  // FINAL (from the scan_NB / scan_ON ranking, 2020 ACI, province-masked)
  NB_A: ee.Geometry.Rectangle([-65.55, 45.75, -64.85, 46.25]),   // Moncton-Sussex-Salisbury: pasture + corn only (potato/barley/wheat are scarce in NB)
  NB_B: ee.Geometry.Rectangle([-64.85, 45.75, -64.15, 46.25]),
  ON_A: ee.Geometry.Rectangle([-80.4, 43.9, -79.7, 44.4]),       // all 5 classes, >=97k px each when pooled with ON_B
  ON_B: ee.Geometry.Rectangle([-81.45, 44.15, -80.75, 44.65]),
  // TEST ONLY: NB potato belt (Florenceville/Perth-Andover). The scan found ~0 here, which looks wrong; this unmasked check settles it.
  TEST_NB_Carleton: ee.Geometry.Rectangle([-67.9, 46.3, -67.2, 46.9]),
  // rejected by the check, kept for comparison:
  REJ_NB_NovaScotia: ee.Geometry.Rectangle([-65.1, 45.0, -64.4, 45.5]),
  REJ_ON_Niagara: ee.Geometry.Rectangle([-80.6, 42.9, -79.9, 43.4])
};

var NAMES = ['Potatoes', 'Pasture', 'Barley', 'Corn', 'Wheat'];
var aci = ee.ImageCollection('AAFC/ACI').filter(ee.Filter.calendarRange(2020, 2020, 'year')).first().select('landcover');
// 140 = Wheat (undifferentiated), 145 = Winter wheat, 146 = Spring wheat -> all class 4
var label = aci.remap([177, 122, 133, 147, 140, 145, 146], [0, 1, 2, 3, 4, 4, 4], 255).rename('label');

Object.keys(AOIS).forEach(function (k) {
  var hist = ee.Dictionary(label.reduceRegion({
    reducer: ee.Reducer.frequencyHistogram(), geometry: AOIS[k], scale: 30, crs: 'EPSG:3979', maxPixels: 1e10
  }).get('label'));
  var counts = ee.List.sequence(0, 4).map(function (c) {
    return ee.Number(hist.get(ee.Number(c).int().format(), 0));
  });
  counts.evaluate(function (v) {
    var line = k + ':  ';
    for (var i = 0; i < 5; i++) line += NAMES[i] + ' ' + v[i] + (v[i] < 20000 ? ' (LOW)' : '') + '   ';
    print(line);
  });
  Map.addLayer(ee.Image().paint(AOIS[k], 0, 2), {palette: ['red']}, k);
});
Map.addLayer(label.updateMask(label.neq(255)), {min: 0, max: 4, palette: ['8B4513', '7CFC00', 'FFD700', 'FF8C00', 'DAA520']}, 'ACI 2020 (5 classes)', false);
Map.setCenter(-67.4, 46.6, 8);
