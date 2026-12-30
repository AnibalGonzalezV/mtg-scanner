const {
  withGradleProperties,
  withAppBuildGradle,
  withSettingsGradle,
  withMainApplication
} = require('expo/config-plugins');

/**
 * Configures Windows D:-drive Gradle/CMake optimizations and registers the local
 * C++/JNI VisionCamera FrameProcessor plugin module (`:mtg-vision-native`).
 */
function withMtgNativeBuild(config) {
  // 1. gradle.properties: arm64-v8a only for local dev (3x faster), safe JVM memory
  config = withGradleProperties(config, (cfg) => {
    const props = [
      { type: 'property', key: 'reactNativeArchitectures', value: 'arm64-v8a' },
      { type: 'property', key: 'org.gradle.jvmargs', value: '-Xmx4096m -XX:MaxMetaspaceSize=1024m' },
      { type: 'property', key: 'newArchEnabled', value: 'true' },
      { type: 'property', key: 'hermesEnabled', value: 'true' },
      { type: 'property', key: 'android.useAndroidX', value: 'true' }
    ];
    for (const p of props) {
      const idx = cfg.modResults.findIndex((item) => item.type === 'property' && item.key === p.key);
      if (idx >= 0) {
        cfg.modResults[idx].value = p.value;
      } else {
        cfg.modResults.push(p);
      }
    }
    return cfg;
  });

  // 2. settings.gradle: include local :mtg-vision-native module
  config = withSettingsGradle(config, (cfg) => {
    const marker = "include ':mtg-vision-native'";
    if (!cfg.modResults.contents.includes(marker)) {
      cfg.modResults.contents += `
include ':mtg-vision-native'
project(':mtg-vision-native').projectDir = new File(rootDir, '../modules/mtg-vision-native/android')
`;
    }
    return cfg;
  });

  // 3. app/build.gradle: D:/.cxx staging dir, ndkVersion, noCompress for mmap, dependency
  config = withAppBuildGradle(config, (cfg) => {
    let contents = cfg.modResults.contents;

    if (!contents.includes('D:/.cxx')) {
      contents = contents.replace(
        /android\s*\{/,
        `android {
    externalNativeBuild {
        cmake {
            buildStagingDirectory file("D:/.cxx")
        }
    }
    androidResources {
        noCompress += ["tflite", "usearch", "sqlite"]
    }`
      );
    }
    contents = contents.replace(
      /ndkVersion\s+rootProject\.ext\.ndkVersion/,
      'ndkVersion "27.3.13750724"'
    );

    if (!contents.includes("project(':mtg-vision-native')")) {
      contents = contents.replace(
        /dependencies\s*\{/,
        `dependencies {
    implementation project(':mtg-vision-native')`
      );
    }

    cfg.modResults.contents = contents;
    return cfg;
  });

  // 4. MainApplication: register MtgVisionNativePackage manually so FrameProcessorPlugin loads reliably
  config = withMainApplication(config, (cfg) => {
    let contents = cfg.modResults.contents;
    if (!contents.includes('com.mtgscanner.vision.MtgVisionNativePackage')) {
      contents = contents.replace(
        /import com\.facebook\.react\.ReactApplication/,
        `import com.facebook.react.ReactApplication\nimport com.mtgscanner.vision.MtgVisionNativePackage`
      );
      contents = contents.replace(
        /PackageList\(this\)\.packages\.apply\s*\{/,
        `PackageList(this).packages.apply {\n              add(MtgVisionNativePackage())`
      );
    }
    cfg.modResults.contents = contents;
    return cfg;
  });

  return config;
}

module.exports = withMtgNativeBuild;
