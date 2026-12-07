import os
import time
import json
import argparse

import cv2
import numpy as np
import torch
from torch.utils import data
from tqdm import tqdm

from data.GloSAR import GloSARataset
from model.model_encoder_SAR4 import Encoder, AttentiveEncoder
from model.model_decoder4 import DecoderTransformer
from utils_tool.utils import *
from utils_tool.metrics import Evaluator

import warnings
warnings.filterwarnings("ignore")

# captions treated as "no change" in GloSAR
NO_CHANGE_SET = {
    "The two SAR images look exactly identical",
    "The overall scene remains the same as before",
    "No significant visual changes have occurred in this specific area",
    "The distribution of the land cover across the entire scene remains the same",
    "There is no discernible semantic difference between the before and after SAR images",
}


def single_seg_metrics(cm):
    """Segmentation metrics from one 2x2 confusion matrix (same formulas as training)."""
    total = cm.sum()
    tp, fp = cm[1, 1], cm[0, 1]
    fn, tn = cm[1, 0], cm[0, 0]

    acc = (tp + tn) / total if total > 0 else 0.0
    acc_bg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc_fg = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # classes without any ground-truth pixel are skipped, same as nanmean in training
    accs = [a for a, d in ((acc_bg, tn + fp), (acc_fg, tp + fn)) if d > 0]
    acc_class = sum(accs) / len(accs) if len(accs) > 0 else 0.0

    iou_bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    iou_fg = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    ious = [v for v, d in ((iou_bg, tn + fp + fn), (iou_fg, tp + fp + fn)) if d > 0]
    miou = sum(ious) / len(ious) if len(ious) > 0 else 0.0

    freq_bg = (tn + fp) / total if total > 0 else 0.0
    freq_fg = (tp + fn) / total if total > 0 else 0.0
    fwiou = freq_bg * iou_bg + freq_fg * iou_fg

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'Acc_seg': float(acc),
        'Acc_class_seg': float(acc_class),
        'mIoU_seg': float(miou),
        'FWIoU_seg': float(fwiou),
        'IoU_Background': float(iou_bg),
        'IoU_Change': float(iou_fg),
        'Precision_Change': float(precision),
        'Recall_Change': float(recall),
        'F1_Change': float(f1),
    }


def hist_of(pred, gt, num_class=2):
    """Confusion matrix for a single sample."""
    cm = np.zeros((num_class, num_class))
    mask = (gt >= 0) & (gt < num_class)
    cm += np.bincount(num_class * gt[mask].astype(int) + pred[mask],
                      minlength=num_class ** 2).reshape(num_class, num_class)
    return cm


def decode_tokens(token_ids, vocab_keys):
    """Token ids -> caption string."""
    return ' '.join(vocab_keys[i] for i in token_ids)


def save_mask_image(mask, path, color):
    """Write a binary mask as a coloured RGB png (red = change, black = background)."""
    mask = mask.astype(np.uint8)
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    rgb[mask == 1] = color
    cv2.imwrite(path, rgb)


def build_model(args, word_vocab):
    """Build the three modules exactly as the training script does."""
    encoder = Encoder(args.network)
    encoder_trans = AttentiveEncoder(train_stage='s1', n_layers=args.n_layers,
                                     feature_size=[args.feat_size, args.feat_size, args.encoder_dim],
                                     heads=args.n_heads)
    decoder = DecoderTransformer(encoder_dim=args.encoder_dim, feature_dim=args.feature_dim,
                                 vocab_size=len(word_vocab), max_lengths=args.max_length,
                                 word_vocab=word_vocab, n_head=args.n_heads,
                                 n_layers=args.decoder_n_layers, dropout=args.dropout,
                                 num_prototypes=args.num_prototypes,
                                 cd_feat_dim=encoder_trans.cd_feature_dim)
    return encoder, encoder_trans, decoder


def main(args, device):
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError('checkpoint not found: {}'.format(args.checkpoint))
    os.makedirs(args.result_dir, exist_ok=True)

    with open(os.path.join(args.list_path + args.vocab_file + '.json'), 'r') as f:
        word_vocab = json.load(f)
    vocab_keys = list(word_vocab.keys())

    # ---------------- model ----------------
    encoder, encoder_trans, decoder = build_model(args, word_vocab)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    encoder.load_state_dict(checkpoint['encoder_dict'])
    encoder_trans.load_state_dict(checkpoint['encoder_trans_dict'], strict=False)
    missing, unexpected = decoder.load_state_dict(checkpoint['decoder_dict'], strict=False)
    if len(missing) > 0:
        print('[decoder] missing keys:', missing)
    if len(unexpected) > 0:
        print('[decoder] unexpected keys:', unexpected)

    encoder.eval().to(device)
    encoder_trans.eval().to(device)
    decoder.eval().to(device)

    # ---------------- data ----------------
    assert args.test_batchsize == 1, 'sample() returns a batch-1 caption, set --test_batchsize 1'
    loader = data.DataLoader(
        GloSARataset(args.data_folder, args.list_path, args.split, args.token_folder, args.vocab_file,
                     args.max_length, args.allow_unk),
        batch_size=args.test_batchsize, shuffle=False, num_workers=args.workers, pin_memory=True)

    rows = []
    references, hypotheses = [], []
    change_refs, change_hyps = [], []
    nochange_refs, nochange_hyps = [], []
    corpus_cm = np.zeros((2, 2))
    change_hit, nochange_hit = 0, 0

    caption_path = os.path.join(args.result_dir, 'captions.txt')
    metrics_path = os.path.join(args.result_dir, 'per_sample_metrics.txt')

    with open(caption_path, 'w') as cap_file:
        cap_file.write('# name\tpred_caption\tref_captions\n')

    start_time = time.time()
    with torch.no_grad():
        for ind, (imgA, imgB, seg_label, token_all, token_all_len, _, _, name) in enumerate(
                tqdm(loader, desc='inference beam=1')):
            imgA = imgA.to(device)
            imgB = imgB.to(device)
            token_all = token_all.squeeze(0).to(device)
            stem = name[0].split('.')[0]

            # backbone + both branches
            feat1, feat2 = encoder(imgA, imgB)
            feat1, feat2, seg_pre, cd_feature = encoder_trans(feat1, feat2)

            # caption with the change token prefix, H_cc kept for the semantic fusion
            seq, caption_hidden, caption_mask = decoder.sample(
                feat1, feat2, k=1, return_hidden=True,
                cd_feat=cd_feature, seg_logits=seg_pre)

            # CC -> CD: re-predict the mask from the generated description
            sem_ref = decoder.build_semantics(caption_hidden, caption_mask, cd_feature)
            seg_out, _, _ = encoder_trans.fuse_and_predict(cd_feature, sem_ref)

            # ---------------- masks ----------------
            pred = np.argmax(seg_out.data.cpu().numpy(), axis=1)      # [1, H, W]
            gt = seg_label.cpu().numpy()                              # [1, H, W]
            cm = hist_of(pred[0], gt[0])
            corpus_cm += cm

            if args.save_mask:
                save_mask_image(pred[0], os.path.join(args.result_dir, stem + '_pred.png'), [0, 0, 255])
                save_mask_image(gt[0], os.path.join(args.result_dir, stem + '_gt.png'), [0, 0, 255])
            if args.save_inputs:
                img_A = cv2.imread(os.path.join(args.data_folder, args.split, 'A', name[0]))
                img_B = cv2.imread(os.path.join(args.data_folder, args.split, 'B', name[0]))
                if img_A is not None:
                    cv2.imwrite(os.path.join(args.result_dir, stem + '_A.png'), img_A)
                if img_B is not None:
                    cv2.imwrite(os.path.join(args.result_dir, stem + '_B.png'), img_B)

            # ---------------- captions ----------------
            img_tokens = list(map(lambda c: [w for w in c if w not in {word_vocab['<START>'],
                                                                       word_vocab['<END>'],
                                                                       word_vocab['<NULL>']}],
                                  token_all.tolist()))
            pred_seq = [w for w in seq if w not in {word_vocab['<START>'], word_vocab['<END>'],
                                                    word_vocab['<NULL>']}]
            references.append(img_tokens)
            hypotheses.append(pred_seq)

            pred_caption = decode_tokens(pred_seq, vocab_keys)
            ref_captions = ['|'.join(decode_tokens(t, vocab_keys) for t in img_tokens)]
            ref_caption = decode_tokens(img_tokens[0], vocab_keys)

            with open(caption_path, 'a') as cap_file:
                cap_file.write('{}\t{}\t{}\n'.format(name[0], pred_caption, ref_captions[0]))

            # ---------------- per-sample metrics ----------------
            sample_seg = single_seg_metrics(cm)
            sample_cap = get_eval_score([img_tokens], [pred_seq])
            row = {'name': name[0]}
            row.update(sample_seg)
            row.update({'Bleu_1': float(sample_cap['Bleu_1']),
                        'Bleu_2': float(sample_cap['Bleu_2']),
                        'Bleu_3': float(sample_cap['Bleu_3']),
                        'Bleu_4': float(sample_cap['Bleu_4']),
                        'METEOR': float(sample_cap['METEOR']),
                        'ROUGE_L': float(sample_cap['ROUGE_L']),
                        'CIDEr': float(sample_cap['CIDEr'])})
            is_nochange = ref_caption.strip() in NO_CHANGE_SET
            row['type'] = 'nochange' if is_nochange else 'change'
            rows.append(row)

            if is_nochange:
                nochange_refs.append(img_tokens)
                nochange_hyps.append(pred_seq)
                if pred_caption.strip() in NO_CHANGE_SET:
                    nochange_hit += 1
            else:
                change_refs.append(img_tokens)
                change_hyps.append(pred_seq)
                if pred_caption.strip() not in NO_CHANGE_SET:
                    change_hit += 1

    elapsed = time.time() - start_time

    # ---------------- per-sample txt ----------------
    header = ('# per-sample metrics (tab separated)\n'
              '# seg: Acc_seg Acc_class_seg mIoU_seg FWIoU_seg IoU_Background IoU_Change '
              'Precision_Change Recall_Change F1_Change\n'
              '# cap: Bleu_1 Bleu_2 Bleu_3 Bleu_4 METEOR ROUGE_L CIDEr '
              '(single-sample values; CIDEr can degenerate to 0 when references are near-identical templates)\n')
    fields = ['name', 'type', 'Acc_seg', 'Acc_class_seg', 'mIoU_seg', 'FWIoU_seg',
              'IoU_Background', 'IoU_Change', 'Precision_Change', 'Recall_Change', 'F1_Change',
              'Bleu_1', 'Bleu_2', 'Bleu_3', 'Bleu_4', 'METEOR', 'ROUGE_L', 'CIDEr']
    with open(metrics_path, 'w') as f:
        f.write(header)
        f.write('\t'.join(fields) + '\n')
        for r in rows:
            f.write('\t'.join(
                [r['name'], r['type']] +
                ['{:.6f}'.format(r[k]) for k in fields[2:]]) + '\n')

    # ---------------- corpus-level summary ----------------
    evaluator = Evaluator(num_class=2)
    evaluator.confusion_matrix = corpus_cm.copy()
    Acc_seg = evaluator.Pixel_Accuracy()
    Acc_class_seg = evaluator.Pixel_Accuracy_Class()
    mIoU_seg, _ = evaluator.Mean_Intersection_over_Union()
    FWIoU_seg = evaluator.Frequency_Weighted_Intersection_over_Union()
    corpus_seg = single_seg_metrics(corpus_cm)

    score_dict = get_eval_score(references, hypotheses)
    corpus = {
        'Acc_seg': float(Acc_seg),
        'Acc_class_seg': float(Acc_class_seg),
        'mIoU_seg': float(mIoU_seg),
        'FWIoU_seg': float(FWIoU_seg),
        'IoU_Background': corpus_seg['IoU_Background'],
        'IoU_Change': corpus_seg['IoU_Change'],
        'Precision_Change': corpus_seg['Precision_Change'],
        'Recall_Change': corpus_seg['Recall_Change'],
        'F1_Change': corpus_seg['F1_Change'],
        'Bleu_1': float(score_dict['Bleu_1']),
        'Bleu_2': float(score_dict['Bleu_2']),
        'Bleu_3': float(score_dict['Bleu_3']),
        'Bleu_4': float(score_dict['Bleu_4']),
        'METEOR': float(score_dict['METEOR']),
        'ROUGE_L': float(score_dict['ROUGE_L']),
        'CIDEr': float(score_dict['CIDEr']),
        'num_samples': len(rows),
        'num_change': len(change_refs),
        'num_nochange': len(nochange_refs),
        'change_acc': float(change_hit / len(change_refs)) if len(change_refs) > 0 else float('nan'),
        'nochange_acc': float(nochange_hit / len(nochange_refs)) if len(nochange_refs) > 0 else float('nan'),
        'time_sec': float(elapsed),
        'checkpoint': args.checkpoint,
    }

    if len(change_refs) > 0:
        change_score = get_eval_score(change_refs, change_hyps)
        corpus['change_group_Bleu_4'] = float(change_score['Bleu_4'])
        corpus['change_group_CIDEr'] = float(change_score['CIDEr'])
    if len(nochange_refs) > 0:
        nochange_score = get_eval_score(nochange_refs, nochange_hyps)
        corpus['nochange_group_Bleu_4'] = float(nochange_score['Bleu_4'])
        corpus['nochange_group_CIDEr'] = float(nochange_score['CIDEr'])

    with open(metrics_path, 'a') as f:
        f.write('\n# corpus-level summary\n')
        for k, v in corpus.items():
            f.write('# {}: {}\n'.format(k, v))

    with open(os.path.join(args.result_dir, 'summary.json'), 'w') as f:
        json.dump(corpus, f, indent=2)

    # ---------------- console ----------------
    print('\n' + '=' * 70)
    print('checkpoint:', args.checkpoint)
    print('samples: {} (change {}, nochange {})'.format(
        len(rows), corpus['num_change'], corpus['num_nochange']))
    print('Acc_seg {:.5f}\tAcc_class_seg {:.5f}\tmIoU_seg {:.5f}\tFWIoU_seg {:.5f}'.format(
        Acc_seg, Acc_class_seg, mIoU_seg, FWIoU_seg))
    print('IoU_Background {:.6f}\tIoU_Change {:.6f}'.format(
        corpus['IoU_Background'], corpus['IoU_Change']))
    print('Precision {:.6f}\tRecall {:.6f}\tF1 {:.6f}'.format(
        corpus['Precision_Change'], corpus['Recall_Change'], corpus['F1_Change']))
    print('Captioning: BLEU-1 {:.5f}\tBLEU-2 {:.5f}\tBLEU-3 {:.5f}\tBLEU-4 {:.5f}\t'
          'Meteor {:.5f}\tRouge {:.5f}\tCider {:.5f}'.format(
              corpus['Bleu_1'], corpus['Bleu_2'], corpus['Bleu_3'], corpus['Bleu_4'],
              corpus['METEOR'], corpus['ROUGE_L'], corpus['CIDEr']))
    print('change_acc {:.6f}\tnochange_acc {:.6f}'.format(
        corpus['change_acc'], corpus['nochange_acc']))
    print('time {:.3f}s'.format(elapsed))
    print('results saved to: {}'.format(os.path.abspath(args.result_dir)))
    print('=' * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Single-checkpoint test for BSSI')
    # data
    parser.add_argument('--sys', default='win', help='system win or linux')
    parser.add_argument('--data_folder', default=r'D:\ZJQ\GloSAR', help='folder with image files')
    parser.add_argument('--list_path', default=r'D:\ZJQ\GLOSAR-main\GLOSAR\data\GloSAR/',
                        help='path of the data lists')
    parser.add_argument('--token_folder', default='./data/GloSAR/tokens/', help='folder with token files')
    parser.add_argument('--vocab_file', default='vocab', help='vocab file name without .json')
    parser.add_argument('--max_length', type=int, default=80, help='max caption length')
    parser.add_argument('--allow_unk', type=int, default=1, help='if unknown token is allowed')
    parser.add_argument('--data_name', default='LEVIR_MCI', help='base name shared by data files')
    parser.add_argument('--split', default='test', help='which split to run: test or val')
    # the single checkpoint to test
    parser.add_argument('--checkpoint', default=r'D:\ZJQ\GLOSAR-main\GLOSAR\models_GLOSAR\baseline_2026-12-07-06-53-54_train_goal_2_85\best_comprehensive\epoch1_IoU_Change_0.653777_Bleu4_0.242840.pth', help='path of the .pth to test')
    parser.add_argument('--result_dir', default='./test_single_result/', help='folder for all outputs')
    parser.add_argument('--save_mask', type=int, default=1, help='1: save pred/gt masks, 0: off')
    parser.add_argument('--save_inputs', type=int, default=0, help='1: also save image A/B')
    parser.add_argument('--test_batchsize', type=int, default=1, help='must stay 1')
    parser.add_argument('--workers', type=int, default=0, help='for data-loading')
    parser.add_argument('--gpu_id', type=int, default=0, help='gpu id used for testing')
    # backbone, keep identical to training
    parser.add_argument('--network', default='segformer-mit_b1', help='backbone used in training')
    parser.add_argument('--encoder_dim', type=int, default=512, help='feature channels of the backbone')
    parser.add_argument('--feat_size', type=int, default=8, help='output grid size of the encoder')
    # model, keep identical to training
    parser.add_argument('--n_heads', type=int, default=8, help='attention heads')
    parser.add_argument('--n_layers', type=int, default=3, help='AttentionEncoder layers')
    parser.add_argument('--decoder_n_layers', type=int, default=1)
    parser.add_argument('--feature_dim', type=int, default=512, help='embedding dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--num_prototypes', type=int, default=16, help='semantic prototypes K')
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device('cuda:{}'.format(args.gpu_id))
        print('Using GPU: {}'.format(torch.cuda.get_device_name(args.gpu_id)))
    else:
        device = torch.device('cpu')
        print('CUDA not available: running on CPU')

    args.save_mask = bool(args.save_mask)
    args.save_inputs = bool(args.save_inputs)
    main(args, device)
