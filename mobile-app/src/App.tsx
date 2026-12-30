import React, { useEffect, useState } from 'react';
import { StyleSheet, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as FileSystem from 'expo-file-system/legacy';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { priceDb } from './db/PriceDatabase';
import { CameraScanner } from './scanner/CameraScanner';
import { initVisionEngine } from './scanner/MtgVisionBridge';

function stripFileScheme(uri: string): string {
  return uri.startsWith('file://') ? uri.slice('file://'.length) : uri;
}

export default function App() {
  const [sqliteCards, setSqliteCards] = useState(0);
  const [sqliteBatchMs, setSqliteBatchMs] = useState(0);
  const [bootStatus, setBootStatus] = useState('Inicializando artefactos locales...');

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const docDir = FileSystem.documentDirectory ?? '';
        const baseDir = `${docDir}mtg_assets/`;
        await FileSystem.makeDirectoryAsync(baseDir, { intermediates: true });

        const sqlitePath = `${baseDir}prices.sqlite`;
        const detPath = `${baseDir}detector_yolox_quad_int8.tflite`;
        const embPath = `${baseDir}embedder_mobilenetv3_int8.tflite`;
        const idxBasePath = `${baseDir}catalog_base.usearch`;
        const idxDeltaPath = `${baseDir}catalog_delta.usearch`;

        const exists = async (uri: string) => (await FileSystem.getInfoAsync(uri)).exists;

        // 1. Open Phase 1 prices.sqlite with op-sqlite
        if (await exists(sqlitePath)) {
          const res = await priceDb.openAt('prices.sqlite', stripFileScheme(baseDir));
          if (mounted) {
            setSqliteCards(res.cardCount);
            setSqliteBatchMs(res.sampleMs);
          }
        }

        // 2. Initialize C++ two-lane engine (LiteRT + OpenCV + USearch v2.26.6 mmap)
        const ok = await initVisionEngine({
          detectorPath: (await exists(detPath)) ? stripFileScheme(detPath) : '',
          embedderPath: (await exists(embPath)) ? stripFileScheme(embPath) : '',
          baseIndexPath: (await exists(idxBasePath)) ? stripFileScheme(idxBasePath) : '',
          deltaIndexPath: (await exists(idxDeltaPath)) ? stripFileScheme(idxDeltaPath) : ''
        });

        if (mounted) {
          setBootStatus(
            ok
              ? 'Engine C++ listo (local-first, 0 red)'
              : 'Esperando artefactos en mtg_assets/'
          );
        }
      } catch (err) {
        if (mounted) {
          setBootStatus(`Boot aviso: ${(err as Error).message}`);
        }
      }
    })();

    return () => {
      mounted = false;
      priceDb.close();
    };
  }, []);

  return (
    <GestureHandlerRootView style={styles.root}>
      <View style={styles.root}>
        <StatusBar style="light" />
        <CameraScanner
          sqliteCards={sqliteCards}
          sqliteBatchMs={sqliteBatchMs}
          bootStatus={bootStatus}
        />
      </View>
    </GestureHandlerRootView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' }
});
