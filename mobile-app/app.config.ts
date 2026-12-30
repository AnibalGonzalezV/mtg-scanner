import type { ExpoConfig } from 'expo/config';

const config: ExpoConfig = {
  name: 'MTG Scanner',
  slug: 'mtg-scanner',
  version: '0.1.0',
  orientation: 'portrait',
  userInterfaceStyle: 'dark',
  newArchEnabled: true,
  assetBundlePatterns: ['**/*'],
  android: {
    package: 'com.mtgscanner.app',
    versionCode: 1,
    permissions: ['android.permission.CAMERA']
  },
  ios: {
    bundleIdentifier: 'com.mtgscanner.app',
    infoPlist: {
      NSCameraUsageDescription:
        'Camera access is required to scan Magic: The Gathering cards in real time.'
    }
  },
  plugins: [
    [
      'react-native-vision-camera',
      {
        cameraPermissionText:
          'Allow MTG Scanner to access your camera to identify Magic cards in real time.',
        enableFrameProcessors: true
      }
    ],
    [
      'expo-build-properties',
      {
        android: {
          compileSdkVersion: 35,
          targetSdkVersion: 35,
          minSdkVersion: 26,
          buildToolsVersion: '35.0.0',
          ndkVersion: '27.3.13750724',
          packagingOptions: {
            pickFirst: [
              'lib/arm64-v8a/libc++_shared.so',
              'lib/arm64-v8a/libfbjni.so',
              'lib/arm64-v8a/libjsi.so'
            ]
          }
        }
      }
    ],
    './plugins/withMtgNativeBuild.js'
  ]
};

export default config;
