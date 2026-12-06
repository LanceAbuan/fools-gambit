import { Dialog, DialogContent } from '../ui';
import type { ChessColor, PromotionPiece } from '../../lib/chess';

const PROMOTIONS: Array<{ piece: PromotionPiece; label: string; glyph: string }> = [
  { piece: 'q', label: 'Queen', glyph: '♕' },
  { piece: 'r', label: 'Rook', glyph: '♖' },
  { piece: 'b', label: 'Bishop', glyph: '♗' },
  { piece: 'n', label: 'Knight', glyph: '♘' },
];

const BLACK_GLYPHS: Record<PromotionPiece, string> = {
  q: '♛',
  r: '♜',
  b: '♝',
  n: '♞',
};

export interface PromotionDialogProps {
  open: boolean;
  color: ChessColor;
  onChoose: (piece: PromotionPiece) => void;
  onCancel: () => void;
}

export function PromotionDialog({ open, color, onChoose, onCancel }: PromotionDialogProps) {
  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onCancel();
      }}
    >
      <DialogContent
        title="Choose a promotion"
        description="Your pawn reached the last rank. Select the piece it becomes."
      >
        <div className="promotion-grid" role="group" aria-label="Promotion piece">
          {PROMOTIONS.map((option) => (
            <button
              key={option.piece}
              type="button"
              className="promotion-option"
              data-color={color}
              onClick={() => onChoose(option.piece)}
              aria-label={`Promote to ${option.label}`}
              autoFocus={option.piece === 'q'}
            >
              <span aria-hidden="true">
                {color === 'w' ? option.glyph : BLACK_GLYPHS[option.piece]}
              </span>
              <span className="label">{option.label}</span>
            </button>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}

export default PromotionDialog;