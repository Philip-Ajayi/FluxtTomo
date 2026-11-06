declare module "3dmol" {
  export interface ViewerSpec {
    backgroundColor?: string;
    antialias?: boolean;
  }

  export interface Vector3 {
    x: number;
    y: number;
    z: number;
  }

  export interface CylinderSpec {
    start: Vector3;
    end: Vector3;
    radius?: number;
    fromCap?: number;
    toCap?: number;
    color?: string;
    dashed?: boolean;
    dashLength?: number;
    gapLength?: number;
    opacity?: number;
  }

  export interface GLViewer {
    addModel(data: string, format: string): unknown;
    setStyle(sel: Record<string, unknown>, style: Record<string, unknown>): void;
    addCylinder(spec: CylinderSpec): unknown;
    removeAllShapes(): void;
    zoomTo(sel?: Record<string, unknown>, duration?: number): void;
    spin(axis?: string | boolean, speed?: number): void;
    render(): void;
    resize(): void;
    clear(): void;
  }

  export function createViewer(
    element: HTMLElement,
    config?: ViewerSpec
  ): GLViewer;
}
