// Define the study area (Area of Interest, AOI) - Absaroka-Beartooth Wilderness
var AOI = ee.Geometry.Rectangle([-111, 45, -109, 45.5]);
Map.centerObject(AOI, 9); // Zoom to the AOI

// Load Sentinel-2 Surface Reflectance (SR) ImageCollection and filter by date, cloud cover, and AOI
var s2 = ee.ImageCollection('COPERNICUS/S2_SR')
  .filterBounds(AOI) // Apply the AOI
  .filterDate('2022-09-01', '2022-09-30') // Adjust date range
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10)); // Filter out cloudy images

// Function to mask clouds based on the cloud probability band
function maskClouds(image) {
  var cloudProb = image.select('MSK_CLDPRB'); // Cloud probability band
  var cloudMask = cloudProb.lt(5); // Threshold for cloud probability
  return image.updateMask(cloudMask); // Mask cloudy pixels
}

// Apply cloud masking to the Sentinel-2 ImageCollection
var cloudFreeS2 = s2.map(maskClouds); // Apply cloud masking

// Function to calculate Normalized Difference Snow Index (NDSI) using bands B3 (Green) and B11 (SWIR)
function addNDSI(image) {
  var ndsi = image.normalizedDifference(['B3', 'B11']).rename('NDSI'); // Calculate NDSI
  return image.addBands(ndsi); // Add NDSI band to image
}

// Apply the NDSI calculation to the cloud-free Sentinel-2 ImageCollection
var snowImages = cloudFreeS2.map(addNDSI); // Apply NDSI calculation

// Commenting out the snow cover binary thresholding
/*
var snowBinary = snowImages.map(function(image) {
  return image.select('NDSI').gt(0.4).rename('snow_present'); // Create a binary snow mask
});
*/

// Create a median image of NDSI
var ndsiMedian = snowImages.select('NDSI').median(); // Get the median NDSI

// Visualization parameters for NDSI
var ndsiVisParams = {
  min: 0,
  max: 1,
  palette: ['blue', 'white']
};

// Add the NDSI layer to the map for visualization
Map.addLayer(ndsiMedian.clip(AOI), ndsiVisParams, 'Median NDSI');

// Export the feature collection as a shapefile (this part may need adjustment if you're not exporting polygons)
Export.image.toDrive({
  image: ndsiMedian,
  description: 'NDSI_AbsarokaBeartooth',
  scale: 30,
  region: AOI,
  fileFormat: 'GeoTIFF'
});

// List all images and their capture times
var imageDates = s2.toList(s2.size());
var dates = ee.List(imageDates).map(function(image) {
  // Create a dictionary with capture time
  return ee.Dictionary({
    'time_start': ee.Image(image).get('system:time_start')
  });
});

// Convert timestamps to human-readable dates
var readableDates = dates.map(function(dict) {
  var timestamp = ee.Number(ee.Dictionary(dict).get('time_start'));
  var date = ee.Date(timestamp);
  return ee.Dictionary({
    'formatted_date': date.format('YYYY-MM-dd HH:mm:ss'),
    'time_start': timestamp
  });
});

// Print the formatted capture times of the images
print('Formatted Image Capture Times:', readableDates);
