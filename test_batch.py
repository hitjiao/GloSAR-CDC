import os
import time
import json
import csv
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

# captions treated as "no change" when computing change / no-change accuracy
NO_CHANGE_SENTENCES = [
    "The two SAR images look exactly identical ",
    "The overall scene remains the same as before ",
    "No significant visual changes have occurred in this specific area ",
    "The distribution of the land cover across the entire scene remains the same ",
    "There is no discernible semantic difference between the before and after SAR images "
]
NO_CHANGE_SET = {s.strip() for s in NO_CHANGE_SENTENCES}


def clean_dir(path):
    """Create the folder, or wipe its content if it already exists."""
    if not os.path.exists(path):
        os.makedirs(path)
        return
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            os.remove(os.path.join(root, name))
        for name in dirs:
            os.rmdir(os.path.join(root, name))


def decode_tokens(token_ids, vocab_keys):
    """Turn token ids into a caption string (same rule as the training script)."""
    return ' '.join(vocab_keys[i] for i in token_ids)


def save_mask(pred, gt, name, save_path, args):
    """Save the predicted mask, the GT mask and the input pair for one sample."""
    stem = name[0].split('.')[0]
    pred = pred[0].astype(np.uint8)
    gt = gt[0].astype(np.uint8)

    pred_rgb = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    gt_rgb = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    # 0 = no-change / background, 1 = change
    pred_rgb[pred == 1] = [0, 0, 255]
    gt_rgb[gt == 1] = [0, 0, 255]

    cv2.imwrite(os.path.join(save_path, stem + '_mask.png'), pred_rgb)
    cv2.imwrite(os.path.join(save_path, stem + '_gt.png'), gt_rgb)

    img_A = cv2.imread(os.path.join(args.data_folder, 'test/A', name[0]))
    img_B = cv2.imread(os.path.join(args.data_folder, 'test/B', name[0]))
    if img_A is not None:
        cv2.imwrite(os.path.join(save_path, stem + '_A.png'), img_A)
    if img_B is not None:
        cv2.imwrite(os.path.join(save_path, stem + '_B.png'), img_B)


def save_caption(pred_caption, ref_caption, name, save_path):
    """Save the predicted and reference captions for one sample."""
    stem = name[0].split('.')[0]
    with open(os.path.join(save_path, stem + '_cap.txt'), 'w') as f:
        f.write('pred_caption: ' + pred_caption + '\n')
        f.write('ref_caption: ' + ref_caption + '\n')


def caption_scores(references, hypotheses):
    """Full caption metric set; returns an empty dict when there is nothing to score."""
    if len(references) == 0:
        return {}
    return get_eval_score(references, hypotheses)


def build_model(args, word_vocab):
    """Build the three modules exactly as Trainer.build_model() does for stage s1."""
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


def test_single_checkpoint(args, checkpoint_path, group_name, device):
    """Evaluate one checkpoint and return its metric dict."""
    print('\n' + '=' * 70)
    print('Testing checkpoint: {}'.format(checkpoint_path))
    print('=' * 70)

    with open(os.path.join(args.list_path + args.vocab_file + '.json'), 'r') as f:
        word_vocab = json.load(f)
    vocab_keys = list(word_vocab.keys())

    weight_name = os.path.basename(checkpoint_path).replace('.pth', '')
    result_path = os.path.join(args.result_root, group_name, weight_name)
    clean_dir(result_path)

    # ---------------- model ----------------
    encoder, encoder_trans, decoder = build_model(args, word_vocab)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    encoder.load_state_dict(checkpoint['encoder_dict'])
    encoder_trans.load_state_dict(checkpoint['encoder_trans_dict'], strict=False)
    missing, unexpected = decoder.load_state_dict(checkpoint['decoder_dict'], strict=False)
    if len(missing) > 0:
        print('[decoder] missing keys: ', missing)
    if len(unexpected) > 0:
        print('[decoder] unexpected keys: ', unexpected)

    encoder.eval().to(device)
    encoder_trans.eval().to(device)
    decoder.eval().to(device)

    # ---------------- data ----------------
    test_loader = data.DataLoader(
        GloSARataset(args.data_folder, args.list_path, 'test', args.token_folder, args.vocab_file,
                     args.max_length, args.allow_unk),
        batch_size=args.test_batchsize, shuffle=False, num_workers=args.workers, pin_memory=True)

    references, hypotheses = [], []
    change_refs, change_hyps = [], []
    nochange_refs, nochange_hyps = [], []
    change_acc, nochange_acc = 0, 0
    evaluator = Evaluator(num_class=2)

    test_start_time = time.time()
    with torch.no_grad():
        for ind, (imgA, imgB, seg_label, token_all, token_all_len, _, _, name) in enumerate(
                tqdm(test_loader, desc='test beam=1')):
            imgA = imgA.to(device)
            imgB = imgB.to(device)
            token_all = token_all.squeeze(0).to(device)

            # backbone + both branches
            feat1, feat2 = encoder(imgA, imgB)
            feat1, feat2, seg_pre, cd_feature = encoder_trans(feat1, feat2)

            # caption with change token prefix; H_cc is needed by the fusion
            seq, caption_hidden, caption_mask = decoder.sample(
                feat1, feat2, k=1, return_hidden=True,
                cd_feat=cd_feature, seg_logits=seg_pre)

            # CC -> CD: re-predict the mask from the generated description
            sem_ref = decoder.build_semantics(caption_hidden, caption_mask, cd_feature)
            seg_out, _, _ = encoder_trans.fuse_and_predict(cd_feature, sem_ref)

            # ---------------- segmentation ----------------
            pred_seg = np.argmax(seg_out.data.cpu().numpy(), axis=1)
            seg_label_np = seg_label.cpu().numpy()
            evaluator.add_batch(seg_label_np, pred_seg)
            if args.save_mask:
                save_mask(pred_seg, seg_label_np, name, result_path, args)

            # ---------------- captioning ----------------
            img_tokens = list(map(lambda c: [w for w in c if w not in {word_vocab['<START>'],
                                                                       word_vocab['<END>'],
                                                                       word_vocab['<NULL>']}],
                                  token_all.tolist()))
            references.append(img_tokens)

            pred_seq = [w for w in seq if w not in {word_vocab['<START>'], word_vocab['<END>'],
                                                    word_vocab['<NULL>']}]
            hypotheses.append(pred_seq)
            assert len(references) == len(hypotheses)

            pred_caption = decode_tokens(pred_seq, vocab_keys) + ' '
            ref_caption = decode_tokens(img_tokens[0], vocab_keys) + ' '
            ref_captions = ''.join(decode_tokens(t, vocab_keys) + ' .    ' for t in img_tokens)

            if args.save_caption:
                save_caption(pred_caption, ref_caption, name, result_path)

            # change / no-change split follows the reference caption
            if ref_caption.strip() in NO_CHANGE_SET:
                nochange_refs.append(img_tokens)
                nochange_hyps.append(pred_seq)
                if pred_caption.strip() in NO_CHANGE_SET:
                    nochange_acc += 1
            else:
                change_refs.append(img_tokens)
                change_hyps.append(pred_seq)
                if pred_caption.strip() not in NO_CHANGE_SET:
                    change_acc += 1

    test_time = time.time() - test_start_time

    # ---------------- segmentation metrics (same formulas as training) ----------------
    Acc_seg = evaluator.Pixel_Accuracy()
    Acc_class_seg = evaluator.Pixel_Accuracy_Class()
    mIoU_seg, _ = evaluator.Mean_Intersection_over_Union()
    FWIoU_seg = evaluator.Frequency_Weighted_Intersection_over_Union()

    conf_mat = evaluator.confusion_matrix
    IoU = np.diag(conf_mat) / (conf_mat.sum(axis=1) + conf_mat.sum(axis=0) - np.diag(conf_mat) + 1e-10)

    tp = conf_mat[1, 1]
    fp = conf_mat[0, 1]
    fn = conf_mat[1, 0]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print('Detection_Test:\n'
          'Acc_seg: {0:.5f}\tAcc_class_seg: {1:.5f}\tmIoU_seg: {2:.5f}\tFWIoU_seg: {3:.5f}'
          .format(Acc_seg, Acc_class_seg, mIoU_seg, FWIoU_seg))
    print(f'IoU_Background: {IoU[0]:.6f}\tIoU_Change: {IoU[1]:.6f}')
    print(f'Precision_Change: {precision:.6f}\tRecall_Change: {recall:.6f}\tF1_Change: {f1:.6f}')

    result = {
        'group': group_name,
        'weight': weight_name,
        'Acc_seg': float(Acc_seg),
        'Acc_class_seg': float(Acc_class_seg),
        'mIoU_seg': float(mIoU_seg),
        'FWIoU_seg': float(FWIoU_seg),
        'IoU_Background': float(IoU[0]),
        'IoU_Change': float(IoU[1]),
        'Precision_Change': float(precision),
        'Recall_Change': float(recall),
        'F1_Change': float(f1),
        'num_test': len(references),
        'test_time': float(test_time),
    }

    # ---------------- caption metrics ----------------
    print('len(nochange_references):', len(nochange_refs))
    print('len(change_references):', len(change_refs))

    if len(nochange_refs) > 0:
        nochange_metric = caption_scores(nochange_refs, nochange_hyps)
        result['nochange_Bleu_4'] = float(nochange_metric['Bleu_4'])
        result['nochange_acc'] = float(nochange_acc / len(nochange_refs))
        print('nochange_metric:\n'
              'BLEU-1: {0:.5f}\tBLEU-2: {1:.5f}\tBLEU-3: {2:.5f}\tBLEU-4: {3:.5f}\t'
              'Meteor: {4:.5f}\tRouge: {5:.5f}\tCider: {6:.5f}'.format(
                  nochange_metric['Bleu_1'], nochange_metric['Bleu_2'], nochange_metric['Bleu_3'],
                  nochange_metric['Bleu_4'], nochange_metric['METEOR'],
                  nochange_metric['ROUGE_L'], nochange_metric['CIDEr']))
        print('nochange_acc:', result['nochange_acc'])

    if len(change_refs) > 0:
        change_metric = caption_scores(change_refs, change_hyps)
        result['change_Bleu_4'] = float(change_metric['Bleu_4'])
        result['change_acc'] = float(change_acc / len(change_refs))
        print('change_metric:\n'
              'BLEU-1: {0:.5f}\tBLEU-2: {1:.5f}\tBLEU-3: {2:.5f}\tBLEU-4: {3:.5f}\t'
              'Meteor: {4:.5f}\tRouge: {5:.5f}\tCider: {6:.5f}'.format(
                  change_metric['Bleu_1'], change_metric['Bleu_2'], change_metric['Bleu_3'],
                  change_metric['Bleu_4'], change_metric['METEOR'],
                  change_metric['ROUGE_L'], change_metric['CIDEr']))
        print('change_acc:', result['change_acc'])

    score_dict = caption_scores(references, hypotheses)
    result.update({
        'Bleu_1': float(score_dict['Bleu_1']),
        'Bleu_2': float(score_dict['Bleu_2']),
        'Bleu_3': float(score_dict['Bleu_3']),
        'Bleu_4': float(score_dict['Bleu_4']),
        'METEOR': float(score_dict['METEOR']),
        'ROUGE_L': float(score_dict['ROUGE_L']),
        'CIDEr': float(score_dict['CIDEr']),
    })
    print('Captioning_Test:\n'
          'Time: {0:.3f}\tBLEU-1: {1:.5f}\tBLEU-2: {2:.5f}\tBLEU-3: {3:.5f}\t'
          'BLEU-4: {4:.5f}\tMeteor: {5:.5f}\tRouge: {6:.5f}\tCider: {7:.5f}'.format(
              test_time, result['Bleu_1'], result['Bleu_2'], result['Bleu_3'], result['Bleu_4'],
              result['METEOR'], result['ROUGE_L'], result['CIDEr']))

    with open(os.path.join(result_path, 'metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)

    del encoder, encoder_trans, decoder, checkpoint
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print('Finished: {}'.format(weight_name))
    return result


def collect_weights(args):
    """Collect (group, folder, [pth...]) for every folder to test."""
    if args.weight_dir:
        dirs = [(os.path.basename(os.path.normpath(args.weight_dir)), args.weight_dir)]
    else:
        dirs = []
        for sub in [s.strip() for s in args.sub_dirs.split(',') if s.strip()]:
            d = os.path.join(args.model_root, sub)
            if os.path.isdir(d):
                dirs.append((sub, d))
            else:
                print('WARN: folder not found, skipped: {}'.format(d))

    groups = []
    for name, d in dirs:
        pths = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.pth'))
        if len(pths) == 0:
            print('WARN: no .pth found in {}'.format(d))
            continue
        groups.append((name, d, pths))
        print('{}: {} checkpoints'.format(name, len(pths)))
        for p in pths:
            print('  ->', p)
    return groups


def write_summary(rows, args):
    """Write summary.csv / summary.json and print a compact table."""
    if len(rows) == 0:
        print('No result to summarise.')
        return

    fields = ['group', 'weight', 'IoU_Change', 'mIoU_seg', 'F1_Change', 'Precision_Change',
              'Recall_Change', 'Bleu_4', 'Bleu_3', 'METEOR', 'ROUGE_L', 'CIDEr']
    csv_path = os.path.join(args.result_root, 'summary.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    with open(os.path.join(args.result_root, 'summary.json'), 'w') as f:
        json.dump(rows, f, indent=2)

    print('\n' + '=' * 100)
    print('{:<24}{:<46}{:>10}{:>10}{:>10}{:>10}'.format(
        'group', 'weight', 'IoU_Chg', 'mIoU', 'BLEU-4', 'METEOR'))
    print('-' * 100)
    for r in rows:
        w = r['weight']
        w = w if len(w) <= 44 else w[:41] + '...'
        print('{:<24}{:<46}{:>10.4f}{:>10.4f}{:>10.4f}{:>10.4f}'.format(
            r['group'], w, r['IoU_Change'], r['mIoU_seg'], r['Bleu_4'], r.get('METEOR', 0.0)))
    print('=' * 100)

    # best checkpoint per folder
    for grp in sorted({r['group'] for r in rows}):
        sub = [r for r in rows if r['group'] == grp]
        best_iou = max(sub, key=lambda r: r['IoU_Change'])
        best_cap = max(sub, key=lambda r: r['Bleu_4'])
        print('[{}] best IoU_Change: {:.4f} ({})\n[{}] best BLEU-4: {:.4f} ({})'.format(
            grp, best_iou['IoU_Change'], best_iou['weight'],
            grp, best_cap['Bleu_4'], best_cap['weight']))

    print('Summary saved to {} and {}'.format(csv_path, os.path.join(args.result_root, 'summary.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Remote_Sensing_Image_Change_Interpretation (test)')
    # data parameters, keep identical to the training script
    parser.add_argument('--sys', default='win', help='system win or linux')
    parser.add_argument('--data_folder', default=r'D:\ZJQ\GloSAR', help='folder with image files')
    parser.add_argument('--list_path', default=r'D:\ZJQ\GLOSAR-main\GLOSAR\data\GloSAR/',
                        help='path of the data lists')
    parser.add_argument('--token_folder', default='./data/GloSAR/tokens/', help='folder with token files')
    parser.add_argument('--vocab_file', default='vocab', help='path of the data lists')
    parser.add_argument('--max_length', type=int, default=80, help='path of the data lists')
    parser.add_argument('--allow_unk', type=int, default=1, help='if unknown token is allowed')
    parser.add_argument('--data_name', default="LEVIR_MCI", help='base name shared by data files.')
    parser.add_argument('--gpu_id', type=int, default=0, help='gpu id used for testing')
    # weights to test
    parser.add_argument('--model_root', default=r'D:\ZJQ\GLOSAR-main\GLOSAR\models_GLOSAR\baseline_2026-12-07-06-53-54_train_goal_2_85',
                        help='training run folder that holds the three best_* sub folders')
    parser.add_argument('--sub_dirs', default='best_detection,best_caption,best_comprehensive',
                        help='sub folders to test, comma separated')
    parser.add_argument('--weight_dir', default='',
                        help='test this single folder instead of the sub folders above')
    parser.add_argument('--result_root', default='./test_result/', help='root of all test results')
    # test setup
    parser.add_argument('--test_batchsize', type=int, default=1, help='batch size, must be 1 (sample is batch-1)')
    parser.add_argument('--workers', type=int, default=0, help='for data-loading')
    parser.add_argument('--save_mask', action='store_true', help='save predicted/GT masks and input pairs')
    parser.add_argument('--save_caption', action='store_true', help='save predicted/reference captions')
    # backbone parameters, keep identical to the training script
    parser.add_argument('--network', default='segformer-mit_b1', help='backbone used in training')
    parser.add_argument('--encoder_dim', type=int, default=512, help='feature channels of the backbone')
    parser.add_argument('--feat_size', type=int, default=8, help='output grid size of the encoder')
    # model parameters, keep identical to the training script
    parser.add_argument('--n_heads', type=int, default=8, help='Multi-head attention in Transformer.')
    parser.add_argument('--n_layers', type=int, default=3, help='Number of layers in AttentionEncoder.')
    parser.add_argument('--decoder_n_layers', type=int, default=1)
    parser.add_argument('--feature_dim', type=int, default=512, help='embedding dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--num_prototypes', type=int, default=16, help='number of semantic prototypes K')
    args = parser.parse_args()

    assert args.test_batchsize == 1, 'sample() produces a batch-1 caption, set --test_batchsize 1'

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device('cuda:{}'.format(args.gpu_id))
        print('Using GPU: {}'.format(torch.cuda.get_device_name(args.gpu_id)))
    else:
        device = torch.device('cpu')
        print('CUDA not available: running on CPU')

    os.makedirs(args.result_root, exist_ok=True)

    groups = collect_weights(args)
    total = sum(len(p) for _, _, p in groups)
    print('Total checkpoints to test: {}'.format(total))

    results = []
    for group_name, folder, pths in groups:
        for pth_path in pths:
            try:
                results.append(test_single_checkpoint(args, pth_path, group_name, device))
            except Exception as e:
                print('\n!!!!!!!!!! failed on {} !!!!!!!!!!'.format(pth_path))
                print('error: {}'.format(e))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    write_summary(results, args)
    print('\nAll checkpoints finished.')
