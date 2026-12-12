// ================================================================
// LIGHT version of the window scan: it only STARTS two export tasks and returns immediately.
// Nothing heavy runs in the browser. The tasks run on Google's servers (a few minutes each);
// you can close the tab. Then download the two CSVs from Drive and run rank_windows.py.
//
//   1. Run this script (takes a second).
//   2. Open the Tasks tab (top right) -> click RUN on scan_NB and scan_ON.
//   3. When they finish, download scan_NB.csv / scan_ON.csv from Drive folder 'crop_scan'.
// ================================================================
var W = 0.7, H = 0.5, SX = 0.35, SY = 0.25, SCALE = 90;          // counts are 90 m pixels: x9 = 30 m pixels
var SEARCH = {
  NB: {pt: [-66.0, 46.5], box: [-68.0, 45.0, -64.0, 48.1]},
  ON: {pt: [-80.0, 44.2], box: [-83.2, 41.9, -74.3, 46.3]}
};
var aci = ee.ImageCollection('AAFC/ACI').filter(ee.Filter.calendarRange(2020, 2020, 'year')).first().select('landcover');
var label = aci.remap([177, 122, 133, 147, 140, 145, 146], [0, 1, 2, 3, 4, 4, 4], 255);
var ind = ee.Image.cat([0, 1, 2, 3, 4].map(function (c) { return label.eq(c); })).rename(['c0', 'c1', 'c2', 'c3', 'c4']).toInt();
var gaul = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level1');

Object.keys(SEARCH).forEach(function (k) {
  var s = SEARCH[k], b = s.box;
  var prov = gaul.filterBounds(ee.Geometry.Point(s.pt)).geometry();
  var masked = ind.updateMask(ee.Image.constant(1).clip(prov));      // PEI / Nova Scotia / Quebec / USA excluded
  var cells = [];
  for (var x = b[0]; x + W <= b[2] + 1e-9; x += SX)
    for (var y = b[1]; y + H <= b[3] + 1e-9; y += SY)
      cells.push(ee.Feature(ee.Geometry.Rectangle([x, y, x + W, y + H]), {prov: k, x0: x, y0: y}));
  var out = masked.reduceRegions({collection: ee.FeatureCollection(cells), reducer: ee.Reducer.sum(),
                                  scale: SCALE, crs: 'EPSG:3979', tileScale: 8});
  Export.table.toDrive({collection: out, description: 'scan_' + k, folder: 'crop_scan', fileFormat: 'CSV',
                        selectors: ['prov', 'x0', 'y0', 'c0', 'c1', 'c2', 'c3', 'c4']});
});
print('Two export tasks created. Open the Tasks tab and click RUN on scan_NB and scan_ON.');
