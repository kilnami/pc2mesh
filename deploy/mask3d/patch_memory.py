"""Avoid retaining auxiliary loss predictions during inference only.

All attention masks and forward computations remain unchanged. Training still
retains all intermediate predictions; inference returns just the final result.
"""
from pathlib import Path

path = Path("/opt/Mask3D/models/mask3d.py")
text = path.read_text()
old = "                predictions_class.append(output_class)\n                predictions_mask.append(outputs_mask)"
new = ("                if not is_eval:\n"
       "                    predictions_class.append(output_class)\n"
       "                    predictions_mask.append(outputs_mask)\n"
       "                else:\n"
       "                    del outputs_mask, attn_mask, decomposed_aux, decomposed_attn\n"
       "                    del batched_aux, batched_attn, batched_pos_enc")
assert text.count(old) == 1, "Upstream forward changed; inspect before patching"
path.write_text(text.replace(old, new))
