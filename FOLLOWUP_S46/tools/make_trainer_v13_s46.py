"""make_trainer_v13_s46.py (S46, D-36): builds trainer v13 from trainer v12 by anchored edits.

    python -I make_trainer_v13_s46.py <v12 trainer> <out trainer>

Every edit names an anchor (whole lines, matched exactly) and the number of times the anchor must occur in v12.
Kinds: 'after' / 'before' insert lines; 'replace' changes one whole line; 'sub' replaces a substring.
The only changed v12 lines are: the three `teacher_max_prob > 0.80` gates (-> args.conf_thresh) and the
`if getattr(args, 'cadg_seed_split', True):` line (-> elif, under a new `if args.val_split:` branch).
Everything else is inserted, each insertion between a '# >v13' and a '# <v13' comment line.
check_v13_diff_s46.py verifies independently that removing those regions and reverting the four lines gives v12.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from v13_blocks_a_s46 import HELPERS  # noqa: E402

V12_SHA = '915347736f4855da'
V13_TAG = 'v13 (S46, D-36)'

ARGS = """# v13 (S46, D-36). Every new flag at its default leaves the v12 behaviour unchanged.
parser.add_argument('--conf_thresh', type=float, default=0.80,
                    help='v13: the confidence threshold of the threshold gate (fixmatch / daep_threshold_baseline), '
                         'the softmax head and the DEviS threshold gate. v12 hardcoded 0.80.')
parser.add_argument('--val_split', type=str, default='',
                    help='v13: val_split_s46.json. The validation images of the labeled domain leave both pools, '
                         'are evaluated every eval-epoch ([val] lines) and choose best_val.pth.')
parser.add_argument('--log_accept', type=int, default=0, choices=[0, 1],
                    help='v13: log per unlabeled domain the accepted share outside the pasted box and its '
                         'precision against the ground truth ([accept] lines). Logging only.')"""

SPLIT = """    v13_info = None                                   # v13 (S46, D-36)
    if args.val_split:
        assert getattr(args, 'cadg_seed_split', True), '--val_split needs the seed split (no --cadg_no_seed_split)'
        assert args.dataset in V13_DOMAIN_NAMES, args.dataset
        lb_idxs, unlabeled_idxs, v13_info = v13_split(args.val_split, args.dataset, lb_domain, data_num, lb_num,
                                                      split_seed, select_labeled_idxs, logging)
    elif getattr(args, 'cadg_seed_split', True):"""

SPLIT_JSON = """    if v13_info is not None:                          # v13 (S46, D-36)
        with open(os.path.join(snapshot_path, 'split_v13.json'), 'w') as f:
            json.dump(v13_info, f, indent=1)"""

VAL_DS = """    val_dataloader = None                             # v13 (S46, D-36)
    if v13_info is not None:
        val_dataset = dataset(base_dir=train_data_path, phase='train', splitid=lb_domain,
                              domain=[lb_domain], selected_idxs=v13_info['val_idxs'],
                              normal_toTensor=normal_toTensor, img_size=args.img_size)
        v13_check_and_filter(v13_info, lb_dataset, ulb_dataset, val_dataset, lb_domain, logging)
        val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True,
                                    generator=torch.Generator().manual_seed(0))   # draws nothing globally"""

TRACK_INIT = """    best_val_dice, best_val_iter, best_val_epoch = -1.0, -1, -1         # v13 (S46, D-36)
    best_val_test_avg, best_val_test_pdm = 0.0, {}"""

RS_SAVE = """        st['v13_val'] = [best_val_dice, best_val_iter, best_val_epoch,   # v13 (S46, D-36)
                         best_val_test_avg, best_val_test_pdm]"""

RS_LOAD = """        if 'v13_val' in st:                            # v13 (S46, D-36)
            (best_val_dice, best_val_iter, best_val_epoch,
             best_val_test_avg, best_val_test_pdm) = st['v13_val']"""

ACC_INIT = """        v13_acc = {}                                   # v13 (S46, D-36): [accept] sums of this window"""

ULB_GT = """            if args.log_accept and args.method != 'oracle_gate':   # v13 (S46, D-36): logging only
                ulb_A_y = ulb_sample['unet_size_label']
                if args.dataset == 'fundus':
                    ulb_A_mask = (ulb_A_y <= 128) * 2
                    ulb_A_mask[ulb_A_y == 0] = 1
                elif args.dataset == 'prostate':
                    ulb_A_mask = ulb_A_y.eq(0).long()
                elif args.dataset == 'MNMS':
                    ulb_A_mask = ulb_A_y.long()
                elif args.dataset in ('BUSI', 'ISIC'):
                    ulb_A_mask = ulb_A_y.eq(255).long()
                ulb_A_mask = ulb_A_mask.long().cuda()"""

W_INIT = """                v13_w = None                                # v13 (S46, D-36): the gate weight, for [accept]"""
W_GATE = """                        v13_w = w_gate                      # v13 (S46, D-36)"""
W_PL = """                    v13_w = pl_mask                         # v13 (S46, D-36)"""
W_DAEP = """                    if args.log_accept:                     # v13 (S46, D-36): w of daep_pseudo_label_loss
                        with torch.no_grad():
                            v13_w = torch.exp(-aw * U_ale_cp.float() - bw * U_epi_cp.float()
                                              - gw * U_dom_img.float().view(-1, 1, 1, 1))"""

ACC_UPD = """                if args.log_accept and v13_w is not None:   # v13 (S46, D-36)
                    with torch.no_grad():
                        v13_ob = (1 - img_box).float()
                        v13_corr = (teacher_pseudo_label == ulb_A_mask).float().unsqueeze(1)
                        v13_accept_update(v13_acc, v13_w.double(), v13_ob.double(), v13_corr.double(),
                                          ulb_sample['dc'].tolist())   # float64: exact pixel counts"""

ACC_LOG = """                if args.log_accept:                         # v13 (S46, D-36)
                    logging.info(f'[accept] iter {iter_num}: ' + v13_accept_text(v13_acc))"""

ASD = """        for n, p in enumerate(part):                   # v13 (S46, D-36): ASD on the test lines
            text += f' asd={domain_val_asd[n]:.2f}'"""

VAL_FN = '''def v13_val_eval(args, model, loader, patch_size, n_part, part, dice_calcu_fn):
    """v13 (S46, D-36): the validation images of the labeled domain (its training folder, no augmentation).
    Label processing and metrics as in test(); the label is the patch-size label of the sample. HD95 and ASD
    are 100 when the prediction or the ground truth of a class is empty (test() scores an empty prediction 100;
    an empty ground truth does not occur in the test folders)."""
    was_training = model.training
    model.eval()
    dice_s, hd_s, asd_s = [0.0] * n_part, [0.0] * n_part, [0.0] * n_part
    n_img, n_empty = 0, 0
    with torch.no_grad():
        for sample in loader:
            mask = sample['unet_size_label']
            if args.dataset == 'fundus':
                lb_mask = (mask <= 128) * 2
                lb_mask[mask == 0] = 1
                mask = lb_mask
            elif args.dataset == 'prostate':
                mask = mask.eq(0).long()
            elif args.dataset == 'MNMS':
                mask = mask.long()
            elif args.dataset in ('BUSI', 'ISIC'):
                mask = mask.eq(255).long()
            data = sample['unet_size_img'].cuda()
            prob = model.get_prob(data)
            pred_label = torch.argmax(prob, dim=1)
            pred_label = torch.from_numpy(
                zoom(pred_label.cpu(), (1, patch_size / data.shape[-2], patch_size / data.shape[-1]), order=0))
            if args.dataset == 'fundus':
                pred_label = to_2d(pred_label); mask = to_2d(mask)
                pred_onehot = pred_label.clone(); mask_onehot = mask.clone()
            elif args.dataset in ('prostate', 'BUSI', 'ISIC'):
                pred_onehot = pred_label.clone().unsqueeze(1)
                mask_onehot = mask.clone().unsqueeze(1)
            elif args.dataset == 'MNMS':
                pred_onehot = to_3d(pred_label); mask_onehot = to_3d(mask)
            dice = dice_calcu_fn(np.asarray(pred_label.cpu()), mask.cpu())
            for j in range(len(data)):
                for ii in range(n_part):
                    pb = np.asarray(pred_onehot[j, ii], dtype=bool)
                    gb = np.asarray(mask_onehot[j, ii], dtype=bool)
                    if not gb.any():
                        n_empty += 1
                    if pb.sum() < 1 or not gb.any():
                        hd_s[ii] += 100.0; asd_s[ii] += 100.0
                    else:
                        hd_s[ii] += float(binary.hd95(pb, gb)); asd_s[ii] += float(binary.asd(pb, gb))
            for ii in range(n_part):
                dice_s[ii] += float(dice[ii]) * len(data)
            n_img += len(data)
    if was_training:
        model.train()
    m = max(n_img, 1)
    out = {'dice': [x / m for x in dice_s], 'hd95': [x / m for x in hd_s], 'asd': [x / m for x in asd_s],
           'n': n_img, 'n_empty_gt': n_empty}
    out['mean_dice'] = float(np.mean(out['dice']))
    return out

'''

VAL_EVAL = """        if val_dataloader is not None:                 # v13 (S46, D-36): checkpoint choice without test images
            v13_vs = v13_val_eval(args, headline_model, val_dataloader, patch_size, n_part, part, dice_calcu_fn)
            v13_ve = v13_val_eval(args, ema_model, val_dataloader, patch_size, n_part, part, dice_calcu_fn)
            v13_h = v13_info['sha256'][:16]
            logging.info(f'[val] epoch {epoch_num+1} iter {iter_num} student {v13_val_text(v13_vs, part)} '
                         f'split_sha256={v13_h}')
            logging.info(f'[val] epoch {epoch_num+1} iter {iter_num} ema {v13_val_text(v13_ve, part)} '
                         f'split_sha256={v13_h}')
            if v13_vs['mean_dice'] > best_val_dice:
                best_val_dice, best_val_iter, best_val_epoch = v13_vs['mean_dice'], iter_num, epoch_num + 1
                best_val_test_avg, best_val_test_pdm = avg_student, val_pdm
                if args.save_model:
                    v13_ck = {'iter': iter_num, 'epoch': epoch_num + 1, 'state_dict': model.state_dict(),
                              'ema_state_dict': ema_model.state_dict(), 'best_val_dice': best_val_dice,
                              'val_split_sha256': v13_info['sha256'], 'v18_config': vars(args)}
                    if model2 is not None:
                        v13_ck['state_dict2'] = model2.state_dict()
                        v13_ck['ema_state_dict2'] = ema_model2.state_dict()
                    torch.save(v13_ck, os.path.join(snapshot_path, 'best_val.pth'))
            logging.info(f'[val] best_val={best_val_dice:.4f} @ iter {best_val_iter} (epoch {best_val_epoch})')
"""

SUMMARY = """    if val_dataloader is not None:                     # v13 (S46, D-36)
        logging.info(f"  Best val dice (student, validation images): {best_val_dice:.6f} "
                     f"at iter {best_val_iter} (epoch {best_val_epoch}); test avg dice there: {best_val_test_avg:.6f}")
        for dc in sorted(best_val_test_pdm.keys()):
            dm = best_val_test_pdm[dc]
            for n, p in enumerate(part):
                logging.info(f"    [val-best] d{dc} {p}: Dice={dm['dice'][n]:.6f}, "
                             f"HD95={dm['hd95'][n]:.4f}, ASD={dm['asd'][n]:.4f}")"""

PROV = """        'v13_val_split_sha256': _sha(args.val_split) if args.val_split else None,   # v13 (S46, D-36)"""

COPY = """    if args.val_split:                                 # v13 (S46, D-36): the split ships with the run
        shutil.copy(args.val_split, os.path.join(code_dir, os.path.basename(args.val_split)))"""

EDITS = [
    ('after', "parser.add_argument('--grad_clip', type=float, default=5.0)", 1, ARGS),
    ('after', "from dataloaders.seed_split import select_labeled_idxs", 1,
     "\n# >>> v13 helpers (S46, D-36). Pure Python; check_v13_diff_s46.py runs this block on CPU."
     + HELPERS.rstrip('\n') + "\n# <<< v13 helpers"),
    ('before', "def normalise_method_args(args):", 1, VAL_FN),
    ('replace', "    if getattr(args, 'cadg_seed_split', True):", 1, SPLIT),
    ('after', "                   'data_num': data_num, 'lb_idxs': list(map(int, lb_idxs))}, f, indent=1)", 1,
     SPLIT_JSON),
    ('after', "        test_dataset.append(cur_dataset)", 1, VAL_DS),
    ('after', "    best_swad_iter = -1", 1, TRACK_INIT),
    ('after', "        tmp = rs_path + '.tmp'", 1, RS_SAVE),
    ('after', "        best_swad_dice = t['best_swad_dice']; best_swad_iter = t['best_swad_iter']", 1, RS_LOAD),
    ('before', "        for i_batch in range(1, args.num_eval_iter + 1):", 1, ACC_INIT),
    ('after', "                ulb_A_mask = ulb_A_mask.long().cuda()", 1, ULB_GT),
    ('after', "                unsup_loss2 = torch.zeros((), device=lb_x_w.device)", 1, W_INIT),
    ('sub', "teacher_max_prob > 0.80", 3, "teacher_max_prob > args.conf_thresh"),
    ('after', "                        w_gate = w_gate * (1 - img_box) + img_box   # pasted box weight = 1", 1, W_GATE),
    ('after', "                    pl_mask = torch.maximum(pl_mask, img_box)", 1, W_PL),
    ('after', "                        alpha_w=aw, beta_w=bw, gamma_w=gw,\n                    )", 1, W_DAEP),
    ('after', "                student_prob = student_out['prob']", 1, ACC_UPD),
    ('after', "                              if k.startswith(('devis_', 'mc_', 'medl_')))\n                )", 1, ACC_LOG),
    ('after', "            text += f' hd={domain_val_hd[n]:.2f}'", 1, ASD),
    ('before', "        # SWAD eval (when enough snapshots exist)", 1, VAL_EVAL.rstrip('\n')),
    ('after', '    logging.info(f"  Best DSDV: {best_dsdv:.6f}")', 1, SUMMARY),
    ('after', "        'cuda': torch.version.cuda, 'evid_default_cfg': _EVID_DEFAULT_CFG,", 1, PROV),
    ('after', '        logging.warning(f"Could not copy revision_modules.py: {e}")', 1, COPY),
]


def find(lines, anchor):
    a = anchor.split('\n')
    return [i for i in range(len(lines) - len(a) + 1) if lines[i:i + len(a)] == a]


def build(src_text):
    lines = src_text.split('\n')
    for kind, anchor, count, text in EDITS:
        if kind == 'sub':
            hits = [i for i, l in enumerate(lines) if anchor in l]
            assert len(hits) == count and all(lines[i].count(anchor) == 1 for i in hits), (anchor, hits)
            for i in hits:
                lines[i] = lines[i].replace(anchor, text)
            continue
        hits = find(lines, anchor)
        assert len(hits) == count == 1, (kind, anchor, len(hits))
        i, k = hits[0], len(anchor.split('\n'))
        new = text.split('\n')
        tail = []
        if kind == 'replace':
            new, tail = new[:-1], new[-1:]           # the changed v12 line stays outside the region
        body = [l for l in new if l.strip()]
        ind = ' ' * min(len(l) - len(l.lstrip(' ')) for l in body)
        new = [ind + '# >v13'] + new + [ind + '# <v13'] + tail
        if kind == 'after':
            lines[i + k:i + k] = new
        elif kind == 'before':
            lines[i:i] = new
        elif kind == 'replace':
            assert k == 1
            lines[i:i + 1] = new
        else:
            raise ValueError(kind)
    out = '\n'.join(lines)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha.startswith(V12_SHA), f'not trainer v12: {sha[:16]}'
    text = raw.decode('utf-8')
    assert '\r\n' not in text
    out = build(text)
    compile(out, dst, 'exec')
    assert os.path.abspath(src) != os.path.abspath(dst)
    with open(dst, 'wb') as f:
        f.write(out.encode('utf-8'))
    print(f'v12 {sha[:16]} -> v13 {hashlib.sha256(out.encode("utf-8")).hexdigest()[:16]} '
          f'({len(text.splitlines())} -> {len(out.splitlines())} lines) written to {dst}')


if __name__ == '__main__':
    main()
