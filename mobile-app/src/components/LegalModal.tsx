import React from 'react';
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';

interface LegalModalProps {
  visible: boolean;
  onClose: () => void;
}

export const LegalModal: React.FC<LegalModalProps> = ({ visible, onClose }) => {
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.card}>
          <Text style={styles.title}>Acerca de / Licencias</Text>
          <ScrollView style={styles.scroll} showsVerticalScrollIndicator={false}>
            <Text style={styles.heading}>Wizards of the Coast Fan Content Policy</Text>
            <Text style={styles.body}>
              MTG Scanner is unofficial Fan Content permitted under the Fan Content Policy.
              Not approved/endorsed by Wizards. Portions of the materials used are property
              of Wizards of the Coast. © Wizards of the Coast LLC.
            </Text>

            <Text style={styles.heading}>Fuentes de Datos (100% Gratuitas)</Text>
            <Text style={styles.body}>
              • Scryfall (Bulk Data default_cards e imágenes de cartas, preservando créditos de artistas).{'\n'}
              • Card Kingdom API v2 (precios referenciales Retail NM y Buylist en USD).{'\n'}
              • MTGJSON (fallback e identificadores).
            </Text>

            <Text style={styles.heading}>Licencias Open-Source Permisivas</Text>
            <Text style={styles.body}>
              • YOLOX-Quad & MobileNetV3-Large (Apache 2.0 / BSD-3){'\n'}
              • LiteRT 1.4.0, OpenCV 4.11.0, USearch v2.26.6 (Apache 2.0){'\n'}
              • React Native, Expo, VisionCamera, Skia, Reanimated, op-sqlite, @gorhom/bottom-sheet (MIT)
            </Text>
          </ScrollView>
          <Pressable style={styles.closeBtn} onPress={onClose}>
            <Text style={styles.closeText}>Cerrar</Text>
          </Pressable>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: { flex: 1, backgroundColor: 'rgba(0,0,0,0.7)', justifyContent: 'center', alignItems: 'center', padding: 20 },
  card: { width: '100%', maxHeight: '78%', backgroundColor: '#111827', borderRadius: 16, borderWidth: 1, borderColor: '#374151', padding: 18 },
  title: { color: '#F9FAFB', fontSize: 18, fontWeight: '800', marginBottom: 12 },
  scroll: { marginBottom: 14 },
  heading: { color: '#93C5FD', fontSize: 12, fontWeight: '700', marginTop: 10, marginBottom: 4 },
  body: { color: '#D1D5DB', fontSize: 12, lineHeight: 18 },
  closeBtn: { backgroundColor: '#2563EB', borderRadius: 10, paddingVertical: 11, alignItems: 'center' },
  closeText: { color: '#FFFFFF', fontWeight: '700', fontSize: 14 }
});
