import React from 'react';
import { StyleSheet, Text, View } from 'react-native';

export interface HudStats {
  uiFps: number;
  l1Fps: number;
  lane1Ms: number;
  lane2Ms: number;
  ramRssMb: number;
  queueDepth: number;
  detectorLoaded: boolean;
  embedderLoaded: boolean;
  indexVectors: number;
  sqliteCards: number;
  sqliteBatchMs: number;
  activeTracks: number;
}

export const TelemetryHud: React.FC<{ stats: HudStats }> = ({ stats }) => {
  return (
    <View style={styles.container} pointerEvents="none">
      <Text style={styles.title}>DEV TELEMETRY · PHASE 4 (OPT -O3 LUT/ROI)</Text>
      <Text style={styles.line}>
        UI FPS: <Text style={styles.ok}>{stats.uiFps.toFixed(0)}</Text>
        {'  '}L1 FPS: <Text style={styles.val}>{stats.l1Fps.toFixed(0)}</Text>
        {'  '}RSS: <Text style={styles.val}>{stats.ramRssMb.toFixed(0)} MB</Text>
      </Text>
      <Text style={styles.line}>
        L1 (det+trk): <Text style={styles.val}>{stats.lane1Ms.toFixed(1)} ms</Text>
        {'  '}L2 (roi+emb+ann): <Text style={styles.val}>{stats.lane2Ms.toFixed(1)} ms</Text>
        {'  '}Q: <Text style={styles.val}>{stats.queueDepth}</Text>
      </Text>
      <Text style={styles.line}>
        Det: <Text style={stats.detectorLoaded ? styles.ok : styles.warn}>{stats.detectorLoaded ? 'OK' : 'OFF'}</Text>
        {'  '}Emb: <Text style={stats.embedderLoaded ? styles.ok : styles.warn}>{stats.embedderLoaded ? 'OK' : 'OFF'}</Text>
        {'  '}Vecs: <Text style={styles.val}>{stats.indexVectors}</Text>
        {'  '}Trk: <Text style={styles.val}>{stats.activeTracks}/16</Text>
      </Text>
      <Text style={styles.line}>
        SQLite: <Text style={styles.val}>{stats.sqliteCards}</Text> cards ({stats.sqliteBatchMs.toFixed(2)} ms/9)
      </Text>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    position: 'absolute',
    top: 44,
    left: 12,
    backgroundColor: 'rgba(10, 14, 22, 0.80)',
    borderColor: 'rgba(255,255,255,0.16)',
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: 10,
    paddingVertical: 7
  },
  title: {
    color: '#93C5FD',
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.5,
    marginBottom: 2
  },
  line: {
    color: '#CBD5E1',
    fontSize: 11,
    fontVariant: ['tabular-nums']
  },
  val: {
    color: '#F8FAFC',
    fontWeight: '700'
  },
  ok: {
    color: '#4ADE80',
    fontWeight: '700'
  },
  warn: {
    color: '#FBBF24',
    fontWeight: '700'
  }
});
