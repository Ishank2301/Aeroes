import type { AerialSample } from '../types/aerial';

export const AERIAL_SAMPLES: AerialSample[] = [
  {
    id: 'drone-perimeter-01',
    filename: 'drone_perimeter_0142.jpg',
    title: 'Industrial Perimeter Quadcopter',
    split: 'test',
    groundTruth: 'drone',
    domainContext: 'security',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_drone_perimeter_1796362214744.jpg', import.meta.url).href,
    description:
      'Commercial quadcopter with payload gimbal hovering above a fenced industrial facility treeline.',
    baselineResult: {
      predictedClass: 'drone',
      confidence: 0.986,
      probabilities: { bird: 0.014, drone: 0.986 },
      detections: [
        {
          id: 'det-dp-1',
          label: 'drone',
          classId: 1,
          confidence: 0.974,
          bbox: { xCenter: 0.505, yCenter: 0.465, width: 0.49, height: 0.31 },
          notes: 'Four-rotor symmetric frame with under-slung optical gimbal and dual landing skids.',
        },
      ],
      sceneSummary:
        'Single rotary-wing UAV localized centrally above industrial perimeter infrastructure; rigid geometric arms and horizontal propeller arcs separate cleanly from avian silhouettes.',
      source: 'baseline',
      inferenceMs: 24.8,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
  {
    id: 'bird-windfarm-02',
    filename: 'bird_windfarm_0319.jpg',
    title: 'Wind Farm Red-Tailed Hawk',
    split: 'test',
    groundTruth: 'bird',
    domainContext: 'windfarm',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_bird_windfarm_1796362216844.jpg', import.meta.url).href,
    description:
      'Soaring raptor gliding across an offshore turbine corridor under overcast maritime lighting.',
    baselineResult: {
      predictedClass: 'bird',
      confidence: 0.992,
      probabilities: { bird: 0.992, drone: 0.008 },
      detections: [
        {
          id: 'det-bw-1',
          label: 'bird',
          classId: 0,
          confidence: 0.981,
          bbox: { xCenter: 0.59, yCenter: 0.41, width: 0.56, height: 0.54 },
          notes: 'Broad feathered wingtips, fanned tail plumage, and organic camber curvature.',
        },
      ],
      sceneSummary:
        'Large avian raptor soaring above coastal wind turbine horizon; slotted primary feathers and asymmetric soaring angle yield high-confidence bird classification.',
      source: 'baseline',
      inferenceMs: 22.4,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
  {
    id: 'bird-runway-03',
    filename: 'bird_runway_0884.jpg',
    title: 'Airport Runway Approach Gulls',
    split: 'valid',
    groundTruth: 'bird',
    domainContext: 'airport',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_bird_runway_1796362217238.jpg', import.meta.url).href,
    description:
      'Pair of coastal gulls crossing an active airport approach corridor ahead of control towers.',
    baselineResult: {
      predictedClass: 'bird',
      confidence: 0.978,
      probabilities: { bird: 0.978, drone: 0.022 },
      detections: [
        {
          id: 'det-br-1',
          label: 'bird',
          classId: 0,
          confidence: 0.962,
          bbox: { xCenter: 0.535, yCenter: 0.26, width: 0.45, height: 0.32 },
          notes: 'Lead gull with arched wings on descent vector.',
        },
        {
          id: 'det-br-2',
          label: 'bird',
          classId: 0,
          confidence: 0.928,
          bbox: { xCenter: 0.735, yCenter: 0.455, width: 0.31, height: 0.35 },
          notes: 'Trailing gull entering runway approach sector.',
        },
      ],
      sceneSummary:
        'Two avian targets detected in airport terminal airspace above parked aircraft and ATC towers; dual-target YOLOv8 localization triggers runway bird-strike caution.',
      source: 'baseline',
      inferenceMs: 26.1,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
  {
    id: 'drone-hexacopter-04',
    filename: 'drone_hexacopter_0512.jpg',
    title: 'High-Altitude Hexacopter UAV',
    split: 'train',
    groundTruth: 'drone',
    domainContext: 'security',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_drone_hexacopter_1796362216218.jpg', import.meta.url).href,
    description:
      'Matte-black carbon-fiber heavy-lift hexacopter carrying an electro-optical sensor turret.',
    baselineResult: {
      predictedClass: 'drone',
      confidence: 0.994,
      probabilities: { bird: 0.006, drone: 0.994 },
      detections: [
        {
          id: 'det-dh-1',
          label: 'drone',
          classId: 1,
          confidence: 0.985,
          bbox: { xCenter: 0.64, yCenter: 0.46, width: 0.7, height: 0.48 },
          notes: 'Carbon-fiber rotor booms, spherical EO/IR gimbal housing, and T-frame landing gear.',
        },
      ],
      sceneSummary:
        'Heavy multi-rotor unmanned aircraft cruising against scattered cumulus background; strong angular chassis geometry produces near-certain UAV detection.',
      source: 'baseline',
      inferenceMs: 23.7,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
  {
    id: 'bird-eagle-05',
    filename: 'bird_alpine_1093.jpg',
    title: 'Alpine Ridge Golden Eagle',
    split: 'train',
    groundTruth: 'bird',
    domainContext: 'environmental',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_bird_eagle_1796362216680.jpg', import.meta.url).href,
    description:
      'Tagged golden eagle gliding above snow-dusted mountain peaks during migration telemetry.',
    baselineResult: {
      predictedClass: 'bird',
      confidence: 0.989,
      probabilities: { bird: 0.989, drone: 0.011 },
      detections: [
        {
          id: 'det-be-1',
          label: 'bird',
          classId: 0,
          confidence: 0.976,
          bbox: { xCenter: 0.61, yCenter: 0.365, width: 0.68, height: 0.63 },
          notes: 'Wide dark feathered span with distinct fingered wingtips and alpine telemetry tag.',
        },
      ],
      sceneSummary:
        'Single large eagle tracked against clear alpine sky; despite dorsal GPS telemetry transmitter, feathered wing contour confirms avian classification.',
      source: 'baseline',
      inferenceMs: 21.9,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
  {
    id: 'drone-urban-06',
    filename: 'drone_urban_0771.jpg',
    title: 'Urban Airspace Micro-Quadcopter',
    split: 'test',
    groundTruth: 'drone',
    domainContext: 'security',
    resolution: '1200 x 896',
    imageUrl: new URL('../assets/images/aerial_drone_urban_1796362217469.jpg', import.meta.url).href,
    description:
      'Compact consumer white quadcopter operating above dense metropolitan high-rise rooftops.',
    baselineResult: {
      predictedClass: 'drone',
      confidence: 0.971,
      probabilities: { bird: 0.029, drone: 0.971 },
      detections: [
        {
          id: 'det-du-1',
          label: 'drone',
          classId: 1,
          confidence: 0.946,
          bbox: { xCenter: 0.505, yCenter: 0.31, width: 0.51, height: 0.18 },
          notes: 'Foldable white polymer fuselage with green navigation LEDs and twin front arms.',
        },
      ],
      sceneSummary:
        'Consumer micro-UAV detected over downtown corridor; compact white body contrasts with sky while green status LEDs and horizontal propeller blur distinguish it from gulls.',
      source: 'baseline',
      inferenceMs: 25.3,
      modelName: 'EfficientNetB0 + YOLOv8n',
    },
  },
];
