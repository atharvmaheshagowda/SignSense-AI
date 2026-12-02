import {
  BarChart2,
  Cpu,
  History,
  Home,
  Layers,
  Settings,
  SquarePlay,
} from 'lucide-react';
import type { PageId } from '../types/signSense';

export interface NavItem {
  id: PageId;
  label: string;
  subtitle: string;
  icon: typeof Home;
}

export const NAV_ITEMS: NavItem[] = [
  {
    id: 'overview',
    label: 'Overview',
    subtitle: 'Local ASL runtime health, model inventory, and dataset summary',
    icon: Home,
  },
  {
    id: 'live',
    label: 'Live Recognition',
    subtitle: 'Real-time ASL recognition with static and dynamic sign detection',
    icon: SquarePlay,
  },
  {
    id: 'dataset',
    label: 'Dataset Collection',
    subtitle: 'Capture and inspect labeled ASL pose and sequence datasets',
    icon: Layers,
  },
  {
    id: 'training',
    label: 'Model Training',
    subtitle: 'Train and validate offline SVM and LSTM recognition models',
    icon: Cpu,
  },
  {
    id: 'analytics',
    label: 'Analytics',
    subtitle: 'Dataset coverage, recognition distributions, and runtime latency',
    icon: BarChart2,
  },
  {
    id: 'history',
    label: 'Recognition History',
    subtitle: 'Persistent local log of committed ASL detections',
    icon: History,
  },
  {
    id: 'settings',
    label: 'Settings',
    subtitle: 'Configure camera device, inference thresholds, and offline speech',
    icon: Settings,
  },
];
