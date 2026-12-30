import { NativeModules } from 'react-native';
import { VisionCameraProxy, type Frame } from 'react-native-vision-camera';
import type { FrameScanResult, NativeTelemetry } from '../types/models';

interface MtgVisionControlNative {
  initEngine(
    detectorPath: string,
    embedderPath: string,
    baseIndexPath: string,
    deltaIndexPath: string
  ): Promise<boolean>;
  resetTracker(): void;
  getTelemetry(): Promise<NativeTelemetry>;
}

const control: MtgVisionControlNative | undefined = NativeModules.MtgVisionControl;

const scanPlugin = VisionCameraProxy.initFrameProcessorPlugin('mtgScanFrame', {});

export function scanFrameNative(frame: Frame): FrameScanResult | null {
  'worklet';
  if (scanPlugin == null) return null;
  return scanPlugin.call(frame) as unknown as FrameScanResult | null;
}

export async function initVisionEngine(paths: {
  detectorPath: string;
  embedderPath: string;
  baseIndexPath: string;
  deltaIndexPath: string;
}): Promise<boolean> {
  if (!control) return false;
  return control.initEngine(
    paths.detectorPath,
    paths.embedderPath,
    paths.baseIndexPath,
    paths.deltaIndexPath
  );
}

export function resetNativeTracker(): void {
  control?.resetTracker();
}

export async function fetchNativeTelemetry(): Promise<NativeTelemetry | null> {
  if (!control) return null;
  return control.getTelemetry();
}
