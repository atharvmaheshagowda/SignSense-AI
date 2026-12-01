import {
  BarChart3,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  Settings,
  Video,
} from 'lucide-react';
import type { PageId } from '../types/signSense';

export interface NavItem {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', label: 'Live Recognition', icon: Video },
  { id: 'dataset', label: 'Dataset Collection', icon: Database },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'history', label: 'Recognition History', icon: History },
  { id: 'settings', label: 'Settings', icon: Settings },
];
