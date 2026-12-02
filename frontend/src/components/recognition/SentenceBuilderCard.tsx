import {
  Delete,
  Pencil,
  Plus,
  Space,
  Square,
  Trash2,
  Undo2,
  Volume2,
} from 'lucide-react';

interface SentenceBuilderCardProps {
  sentenceText: string;
  speaking: boolean;
  canAddSign: boolean;
  autoSpeak: boolean;
  onAddSign: () => void;
  onBackspace: () => void;
  onUndo: () => void;
  onSpace: () => void;
  onClear: () => void;
  onSpeak: () => void;
  onStopSpeech: () => void;
  onToggleAutoSpeak: (enabled: boolean) => void;
}

export function SentenceBuilderCard({
  sentenceText,
  speaking,
  canAddSign,
  autoSpeak,
  onAddSign,
  onBackspace,
  onUndo,
  onSpace,
  onClear,
  onSpeak,
  onStopSpeech,
  onToggleAutoSpeak,
}: SentenceBuilderCardProps) {
  return (
    <section className="ss-panel rounded-[18px] p-4.5 flex flex-col justify-between">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <Pencil className="h-4.5 w-4.5 text-[#D97736]" aria-hidden="true" />
            <h2 className="text-[17px] xl:text-[18px] font-semibold tracking-tight text-[#F3F1ED]">
              Sentence Builder
            </h2>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!canAddSign}
              onClick={onAddSign}
              title="Add current sign (Shortcut: Space)"
              className="inline-flex items-center gap-1 rounded-[8px] border border-[#38332F] bg-[#191716] px-2.5 py-1 text-[11.5px] font-medium text-[#E3DED7] hover:bg-[#272421] disabled:opacity-40 disabled:pointer-events-none cursor-pointer"
            >
              <Plus className="h-3 w-3 text-[#D97736]" aria-hidden="true" />
              Add
            </button>
            <button
              type="button"
              onClick={onBackspace}
              title="Delete last token/character (Shortcut: Backspace)"
              className="inline-flex items-center gap-1 rounded-[8px] border border-[#38332F] bg-[#191716] px-2.5 py-1 text-[11.5px] font-medium text-[#A7A09A] hover:text-[#F3F1ED] hover:bg-[#272421] cursor-pointer"
            >
              <Delete className="h-3 w-3" aria-hidden="true" />
              Back
            </button>
            <button
              type="button"
              onClick={onSpace}
              title="Insert word space (Shortcut: Enter)"
              className="inline-flex items-center gap-1 rounded-[8px] border border-[#38332F] bg-[#191716] px-2.5 py-1 text-[11.5px] font-medium text-[#A7A09A] hover:text-[#F3F1ED] hover:bg-[#272421] cursor-pointer"
            >
              <Space className="h-3 w-3" aria-hidden="true" />
              Space
            </button>
          </div>
        </div>

        <div
          aria-label="Recognized sentence output"
          className="mt-2.5 flex min-h-[54px] items-center justify-between gap-3 rounded-[12px] border border-[#38332F] bg-[#191716] px-4 py-2.5"
        >
          <p className="min-w-0 flex-1 break-words text-[17px] sm:text-[19px] font-semibold tracking-wide text-[#F3F1ED]">
            {sentenceText ? (
              sentenceText
            ) : (
              <span className="text-[13.5px] font-normal text-[#77716B]">
                Sign a stabilized gesture or press Space to build a sentence...
              </span>
            )}
          </p>

          <button
            type="button"
            onClick={onSpeak}
            aria-label="Speak sentence"
            title="Speak current sentence"
            className="flex h-8.5 w-8.5 shrink-0 items-center justify-center rounded-[10px] border border-[#38332F] bg-[#272421] text-[#F3F1ED] hover:bg-[#332E2A] transition-colors cursor-pointer"
          >
            <Volume2 className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="mt-3 flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onSpeak}
            className="inline-flex h-9 items-center gap-2 rounded-[10px] bg-[#D97736] px-4 text-[13px] font-semibold text-[#F3F1ED] hover:bg-[#E58643] transition-colors cursor-pointer"
          >
            <Volume2 className="h-4 w-4" aria-hidden="true" />
            {speaking ? 'Speaking...' : 'Speak'}
          </button>

          <button
            type="button"
            onClick={onStopSpeech}
            className="inline-flex h-9 items-center gap-2 rounded-[10px] border border-[#38332F] bg-[#2B2724] px-3.5 text-[13px] font-medium text-[#E3DED7] hover:bg-[#36312D] transition-colors cursor-pointer"
          >
            <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
            Stop
          </button>

          <button
            type="button"
            onClick={onUndo}
            className="inline-flex h-9 items-center gap-2 rounded-[10px] border border-[#38332F] bg-[#2B2724] px-3.5 text-[13px] font-medium text-[#E3DED7] hover:bg-[#36312D] transition-colors cursor-pointer"
          >
            <Undo2 className="h-4 w-4" aria-hidden="true" />
            Undo
          </button>

          <button
            type="button"
            onClick={onClear}
            title="Clear sentence (Shortcut: C)"
            className="inline-flex h-9 items-center gap-2 rounded-[10px] border border-[#38332F] bg-[#2B2724] px-3.5 text-[13px] font-medium text-[#E3DED7] hover:bg-[#36312D] transition-colors cursor-pointer"
          >
            <Trash2 className="h-4 w-4" aria-hidden="true" />
            Clear
          </button>
        </div>

        <label className="inline-flex items-center gap-2.5 text-[13px] font-medium text-[#E3DED7] cursor-pointer select-none">
          <span>Auto-Speak</span>
          <button
            type="button"
            role="switch"
            aria-checked={autoSpeak}
            aria-label="Toggle Auto-Speak"
            onClick={() => onToggleAutoSpeak(!autoSpeak)}
            className={`relative inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D97736] ${
              autoSpeak
                ? 'border-[#D97736] bg-[#D97736]'
                : 'border-[#38332F] bg-[#191716]'
            }`}
          >
            <span
              className={`inline-block h-4.5 w-4.5 transform rounded-full bg-[#F3F1ED] shadow transition-transform ${
                autoSpeak ? 'translate-x-5.5' : 'translate-x-0.5'
              }`}
            />
          </button>
        </label>
      </div>
    </section>
  );
}
