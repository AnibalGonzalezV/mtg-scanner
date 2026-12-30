const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Allow bundling local ML/index/SQLite assets if placed under assets/
config.resolver.assetExts.push('tflite', 'usearch', 'sqlite');

module.exports = config;
