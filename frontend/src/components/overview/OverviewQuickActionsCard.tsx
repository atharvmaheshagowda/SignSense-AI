import { ArrowRight, Cpu, Database, Video, Zap } from 'lucide-react';
import type { PageId } from '../../types/signSense';

interface OverviewQuickActionsCardProps {
  onNavigate: (page: PageId) => void;
}

export function OverviewQuickActionsCard({
  onNavigate,
}: OverviewQuickActionsCardProps) {
  const actions: Array<{
    id: PageId;
    title: string;
    description: string;
    icon: typeof Video;
    primary?: boolean;
  }> = [
    {
      id: 'live',
      title: 'Start Live Recognition',
      description: 'Open webcam stream, hand landmarks, sentence builder & speech',
      icon: Video,
      primary: true,
    },
    {
      id: 'dataset',
      title: 'Collect Dataset',
      description: 'Record labeled dynamic ASL gesture sequences with live skeleton preview',
      icon: Database,
    },
    {
      id: 'training',
      title: 'Train Dynamic Model',
      description: 'Run staged Keras LSTM training, validation, and model inspection',
      icon: Cpu,
    },
  ];

  return (
    <section className="ss-panel h-full rounded-[18px] p-4 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Zap className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
            <div>
              <h2 className="text-[16.5px] font-semibold tracking-tight text-[#F3F1ED]">
                Quick Actions
              </h2>
              <p className="text-[11.5px] text-[#A7A09A]">
                Launch core offline recognition, data, and training workflows
              </p>
            </div>
          </div>
        </div>

        <div className="mt-3.5 space-y-2.5">
          {actions.map((action) => {
            const Icon = action.icon;
            return (
              <button
                key={action.id}
                type="button"
                onClick={() => onNavigate(action.id)}
                className={`group flex w-full items-center justify-between gap-3 rounded-[12px] border px-4 py-3 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] cursor-pointer ${
                  action.primary
                    ? 'border-[#D97736] bg-[#D97736] text-[#F3F1ED] hover:bg-[#E58643]'
                    : 'border-[#38332F] bg-[#191716] text-[#F3F1ED] hover:bg-[#272421]'
                }`}
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-[10px] border ${
                      action.primary
                        ? 'border-[#F3F1ED]/25 bg-[#171615]/20 text-[#F3F1ED]'
                        : 'border-[#38332F] bg-[#22201E] text-[#D97736]'
                    }`}
                  >
                    <Icon className="h-4.5 w-4.5" aria-hidden="true" />
                  </div>
                  <div className="min-w-0">
                    <p className="truncate text-[14px] font-semibold leading-tight">
                      {action.title}
                    </p>
                    <p
                      className={`mt-0.5 truncate text-[11.5px] ${
                        action.primary ? 'text-[#F3F1ED]/90' : 'text-[#A7A09A]'
                      }`}
                    >
                      {action.description}
                    </p>
                  </div>
                </div>

                <ArrowRight
                  className={`h-4 w-4 shrink-0 transition-transform group-hover:translate-x-0.5 ${
                    action.primary ? 'text-[#F3F1ED]' : 'text-[#A7A09A]'
                  }`}
                  aria-hidden="true"
                />
              </button>
            );
          })}
        </div>
      </div>
    </section>
  );
}
