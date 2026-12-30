import { NativeModules } from 'react-native';
import { VisionCameraProxy, type Frame } from 'react-native-vision-camera';
import type { CornerOcrResult, FrameScanResult, NativeTelemetry } from '../types/models';

interface MtgVisionControlNative {
  initEngine(
    detectorPath: string,
    embedderPath: string,
    baseIndexPath: string,
    deltaIndexPath: string
  ): Promise<boolean>;
  reloadDeltaIndex(deltaIndexPath: string): Promise<boolean>;
  setOcrEnabled(enabled: boolean): void;
  recognizeCornerOcr(trackId: number): Promise<CornerOcrResult | null>;
  sha256File(filePath: string): Promise<string>;
  gunzipFile(srcGzPath: string, destPath: string): Promise<number>;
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

export async function reloadDeltaIndexNative(deltaPath: string): Promise<boolean> {
  if (!control) return false;
  return control.reloadDeltaIndex(deltaPath);
}

export function setNativeOcrEnabled(enabled: boolean): void {
  control?.setOcrEnabled(enabled);
}

export async function recognizeCornerOcrNative(trackId: number): Promise<CornerOcrResult | null> {
  if (!control) return null;
  return control.recognizeCornerOcr(trackId);
}

export async function sha256NativeFile(filePath: string): Promise<string> {
  if (!control) throw new Error('MtgVisionControl native module unavailable');
  return control.sha256File(filePath);
}

export async function gunzipNativeFile(srcGzPath: string, destPath: string): Promise<number> {
  if (!control) throw new Error('MtgVisionControl native module unavailable');
  return control.gunzipFile(srcGzPath, destPath);
}

export function resetNativeTracker(): void {
  control?.resetTracker();
}

export async function fetchNativeTelemetry(): Promise<NativeTelemetry | null> {
  if (!control) return null;
  return control.getTelemetry();
}
