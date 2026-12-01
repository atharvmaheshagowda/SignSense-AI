import type { ReactNode } from 'react';
import { Inbox } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  icon?: ReactNode;
  action?: ReactNode;
}

export function EmptyState({ title, description, icon, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#33302D] bg-[#1B1918] px-6 py-12 text-center">
      <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-[#22201E] border border-[#33302D] text-[#A39D95]">
        {icon ?? <Inbox className="h-5 w-5" aria-hidden="true" />}
      </div>
      <h3 className="mt-3 text-sm font-semibold text-[#F3F1ED]">{title}</h3>
      <p className="mt-1 max-w-sm text-xs text-[#A39D95]">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
