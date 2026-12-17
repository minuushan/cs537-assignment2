"""Follow up runs for the long number observation.

Encoder decoder, identical to base_encdec_100k except training digit lengths.
A full_num: 1 to 9 integer digits, 1 to 6 decimal digits.
B part_num: 1 to 5 integer digits, 1 to 3 decimal digits.
Evaluation sets unchanged from the first round.
"""
import os
import torch
import data
import train

data.CONFIGS['full_num'] = dict(int_len=(1, 9), frac_len=(1, 6))
data.CONFIGS['part_num'] = dict(int_len=(1, 5), frac_len=(1, 3))

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs('results_followup', exist_ok=True)
    sets = train.eval_sets(500)
    for name, cfg in [('followup_full_num', 'full_num'), ('followup_part_num', 'part_num')]:
        c = {**train.DEFAULT, 'train_cfg': cfg}
        train.run(name, c, sets, 'results_followup', device)
    print('done on', device)
