import React, { useEffect, useState } from 'react';
import { StyleSheet, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as FileSystem from 'expo-file-system/legacy';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { readActivePointer, syncAssetsAtomically } from './db/AtomicUpdater';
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
  const [updateStatus, setUpdateStatus] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const docDir = FileSystem.documentDirectory ?? '';
        const baseDir = `${docDir}mtg_assets/`;
        await FileSystem.makeDirectoryAsync(baseDir, { intermediates: true });

        const exists = async (uri: string) => (await FileSystem.getInfoAsync(uri)).exists;

        // 1. Prefer versioned active_db.json pointer if present, fallback to local prices.sqlite
        const ptr = await readActivePointer(baseDir);
        const preferredDbName = ptr?.pricesFile ?? 'prices.sqlite';
        const activeDbUri = (await exists(`${baseDir}${preferredDbName}`))
          ? `${baseDir}${preferredDbName}`
          : `${baseDir}prices.sqlite`;

        if (await exists(activeDbUri)) {
          const dbName = activeDbUri.slice(baseDir.length);
          const res = await priceDb.openAt(dbName, stripFileScheme(baseDir));
          if (mounted) {
            setSqliteCards(res.cardCount);
            setSqliteBatchMs(res.sampleMs);
          }
        }

        // 2. Initialize C++ two-lane engine (LiteRT 2 threads L1/L2 + OpenCV ROI + USearch v2.26.6)
        const detPath = `${baseDir}detector_yolox_quad_int8.tflite`;
        const embPath = `${baseDir}embedder_mobilenetv3_int8.tflite`;
        const idxBasePath = `${baseDir}catalog_base.usearch`;
        const deltaName = ptr?.deltaVersion ? `catalog_delta_${ptr.deltaVersion}.usearch` : 'catalog_delta.usearch';
        const idxDeltaUri = (await exists(`${baseDir}${deltaName}`))
          ? `${baseDir}${deltaName}`
          : `${baseDir}catalog_delta.usearch`;

        const ok = await initVisionEngine({
          detectorPath: (await exists(detPath)) ? stripFileScheme(detPath) : '',
          embedderPath: (await exists(embPath)) ? stripFileScheme(embPath) : '',
          baseIndexPath: (await exists(idxBasePath)) ? stripFileScheme(idxBasePath) : '',
          deltaIndexPath: (await exists(idxDeltaUri)) ? stripFileScheme(idxDeltaUri) : ''
        });

        if (mounted) {
          setBootStatus(
            ok
              ? 'Engine C++ listo (local-first, 0 red en escaneo)'
              : 'Esperando artefactos en mtg_assets/'
          );
        }

        // 3. Non-blocking background check for daily prices.sqlite.gz / weekly delta updates
        syncAssetsAtomically(baseDir).then((outcome) => {
          if (!mounted) return;
          if (outcome.status === 'updated') {
            setSqliteCards(priceDb.cardCount);
            setUpdateStatus(`Actualizado (${outcome.activePointer?.pricesVersion ?? 'nuevo'})`);
          } else if (outcome.status === 'rolled_back') {
            setUpdateStatus('Update abortado (BD previa intacta)');
          }
        });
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
          updateStatus={updateStatus}
        />
      </View>
    </GestureHandlerRootView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' }
});
