import React from 'react';
import { Lightbulb, Lock, Speaker, Tv, Wind } from 'lucide-react';

export const APPLIANCE_META: Record<
  string,
  { displayName: string; subtitle: string; risk: string; color: string }
> = {
  AirConditioner: {
    displayName: 'Air Conditioner',
    subtitle: 'Climate & Temp',
    risk: 'MEDIUM RISK',
    color: '#38bdf8',
  },
  BluetoothSpeaker: {
    displayName: 'Bluetooth Speaker',
    subtitle: 'Audio Playback',
    risk: 'LOW RISK',
    color: '#22d3ee',
  },
  Doorlock: {
    displayName: 'Door Lock',
    subtitle: 'Smart Security',
    risk: 'HIGH RISK',
    color: '#f59e0b',
  },
  ElectricLight: {
    displayName: 'Electric Light',
    subtitle: 'Room Lighting',
    risk: 'LOW RISK',
    color: '#facc15',
  },
  TV: {
    displayName: 'TV',
    subtitle: 'Multiview Channels',
    risk: 'LOW RISK',
    color: '#60a5fa',
  },
};

export const ApplianceArt: React.FC<{ appliance: string; active?: boolean }> = ({ appliance, active }) => {
  const stroke = active ? '#38bdf8' : '#94a3b8';
  switch (appliance) {
    case 'AirConditioner':
      return <Wind size={34} color={stroke} />;
    case 'BluetoothSpeaker':
      return <Speaker size={34} color={stroke} />;
    case 'Doorlock':
      return <Lock size={34} color={active ? '#f59e0b' : stroke} />;
    case 'ElectricLight':
      return <Lightbulb size={34} color={active ? '#facc15' : stroke} />;
    case 'TV':
    default:
      return <Tv size={34} color={stroke} />;
  }
};
