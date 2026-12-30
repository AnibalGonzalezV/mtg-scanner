import React, { memo, useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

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

const TelemetryHudComponent: React.FC<{ stats: HudStats }> = ({ stats }) => {
  const [expanded, setExpanded] = useState(false);

  if (!expanded) {
    return (
      <View style={styles.containerWrap} pointerEvents="box-none">
        <Pressable
          style={styles.compactPill}
          hitSlop={8}
          onPress={() => setExpanded(true)}
        >
          <Text style={styles.compactText}>
            HUD · <Text style={styles.ok}>{stats.uiFps.toFixed(0)} FPS</Text>
          </Text>
        </Pressable>
      </View>
    );
  }

  return (
    <View style={styles.containerWrap} pointerEvents="box-none">
      <Pressable
        style={styles.container}
        onPress={() => setExpanded(false)}
      >
        <View style={styles.headerRow}>
          <Text style={styles.title}>DEV TELEMETRY · PHASE 5</Text>
          <Text style={styles.collapseHint}>▲</Text>
        </View>
        <Text style={styles.line}>
          UI: <Text style={styles.ok}>{stats.uiFps.toFixed(0)} FPS</Text>
          {'  '}L1: <Text style={styles.val}>{stats.l1Fps.toFixed(0)} FPS</Text>
          {'  '}RSS: <Text style={styles.val}>{stats.ramRssMb.toFixed(0)}M</Text>
        </Text>
        <Text style={styles.line}>
          L1: <Text style={styles.val}>{stats.lane1Ms.toFixed(1)}ms</Text>
          {'  '}L2: <Text style={styles.val}>{stats.lane2Ms.toFixed(1)}ms</Text>
          {'  '}Q: <Text style={styles.val}>{stats.queueDepth}</Text>
        </Text>
        <Text style={styles.line}>
          Det:<Text style={stats.detectorLoaded ? styles.ok : styles.warn}>{stats.detectorLoaded ? 'OK' : 'OFF'}</Text>
          {' '}Emb:<Text style={stats.embedderLoaded ? styles.ok : styles.warn}>{stats.embedderLoaded ? 'OK' : 'OFF'}</Text>
          {' '}V:{stats.indexVectors} T:{stats.activeTracks}/16
        </Text>
        <Text style={styles.line}>
          DB: <Text style={styles.val}>{stats.sqliteCards}</Text> ({stats.sqliteBatchMs.toFixed(1)}ms/9)
        </Text>
      </Pressable>
    </View>
  );
};

export const TelemetryHud = memo(TelemetryHudComponent);

const styles = StyleSheet.create({
  containerWrap: {
    position: 'absolute',
    top: 44,
    left: 10,
    zIndex: 25,
    elevation: 25
  },
  compactPill: {
    backgroundColor: 'rgba(10, 14, 22, 0.80)',
    borderColor: 'rgba(255,255,255,0.16)',
    borderWidth: 1,
    borderRadius: 14,
    paddingHorizontal: 10,
    paddingVertical: 5
  },
  compactText: {
    color: '#93C5FD',
    fontSize: 10,
    fontWeight: '700',
    fontVariant: ['tabular-nums']
  },
  container: {
    maxWidth: 235,
    backgroundColor: 'rgba(10, 14, 22, 0.84)',
    borderColor: 'rgba(255,255,255,0.16)',
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: 9,
    paddingVertical: 6
  },
  headerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 2
  },
  collapseHint: {
    color: '#93C5FD',
    fontSize: 9,
    marginLeft: 8
  },
  title: {
    color: '#93C5FD',
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.4,
    marginBottom: 2
  },
  line: {
    color: '#CBD5E1',
    fontSize: 10,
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
