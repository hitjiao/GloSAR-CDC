import os
import torch.optim
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils import data
import argparse
import collections
import json

from tqdm import tqdm

from data.GloSAR import GloSARataset
from model.model_encoder_SAR4 import Encoder, AttentiveEncoder

from model.model_decoder4 import DecoderTransformer

from utils_tool.utils import *
from utils_tool.metrics import Evaluator
import warnings
warnings.filterwarnings("ignore")


class Trainer(object):
    def __init__(self, args):
        """
        Training and validation.
        """
        self.start_train_goal = args.train_goal
        self.args = args
        random_str = str(random.randint(10, 100))
        name = 'baseline_' + time_file_str() + f'_train_goal_{args.train_goal}_' + random_str
        self.args.savepath = os.path.join(args.savepath, name)
        if not os.path.exists(self.args.savepath):
            os.makedirs(self.args.savepath)
        self.log = open(os.path.join(self.args.savepath, '{}.log'.format(name)), 'w')
        print_log('=>datset: {}'.format(args.data_name), self.log)
        print_log('=>network: {}'.format(args.network), self.log)
        print_log('=>encoder_lr: {}'.format(args.encoder_lr), self.log)
        print_log('=>decoder_lr: {}'.format(args.decoder_lr), self.log)
        print_log('=>num_epochs: {}'.format(args.num_epochs), self.log)
        print_log('=>train_batchsize: {}'.format(args.train_batchsize), self.log)
        print_log('=>semantic prototypes: K={}'.format(args.num_prototypes), self.log)
        print_log('=>change tokens: enabled (multi-scale pooling)', self.log)
        print_log('=>semantic fusion (CC->CD): enabled', self.log)

        # model save folders
        self.det_save_dir = os.path.join(self.args.savepath, 'best_detection')    # best detection
        self.cap_save_dir = os.path.join(self.args.savepath, 'best_caption')      # best caption
        self.comp_save_dir = os.path.join(self.args.savepath, 'best_comprehensive')  # best IoU + BLEU
        os.makedirs(self.det_save_dir, exist_ok=True)
        os.makedirs(self.cap_save_dir, exist_ok=True)
        os.makedirs(self.comp_save_dir, exist_ok=True)

        self.best_iou_change = 0.0    # best change IoU
        self.best_bleu4 = 0.0         # best BLEU-4
        self.best_composite = 0.0     # best IoU_Change + BLEU-4
        self.max_ckpt_keep = 3        # keep at most 3 checkpoints per folder

        self.det_ckpt_list = []       # [(score, path), ...]
        self.cap_ckpt_list = []       # [(score, path), ...]
        self.comp_ckpt_list = []      # [(score, path), ...]

        # early stopping counters
        self.no_improve_det = 0       # epochs without detection gain
        self.no_improve_cap = 0       # epochs without caption gain
        self.no_improve_comp = 0      # epochs without composite gain

        # ==================================================
        self.start_epoch = 0
        with open(os.path.join(args.list_path + args.vocab_file + '.json'), 'r') as f:
            self.word_vocab = json.load(f)
        # Initialize / load checkpoint
        self.build_model()
        # Loss function
        self.criterion_cap = torch.nn.CrossEntropyLoss().cuda()
        self.criterion_det = torch.nn.CrossEntropyLoss().cuda()
        # Custom dataloaders
        if args.data_name == 'LEVIR_MCI':
            self.train_loader = data.DataLoader(
                GloSARataset(args.data_folder, args.list_path, 'train', args.token_folder, args.vocab_file,
                             args.max_length, args.allow_unk),
                batch_size=args.train_batchsize, shuffle=True, num_workers=args.workers, pin_memory=True)
            self.val_loader = data.DataLoader(
                GloSARataset(args.data_folder, args.list_path, 'val', args.token_folder, args.vocab_file,
                             args.max_length, args.allow_unk),
                batch_size=args.val_batchsize, shuffle=False, num_workers=args.workers, pin_memory=True)

        self.index_i = 0
        self.nan_skip_count = 0   # skipped steps due to non-finite loss/grad
        # 6 columns: 0 batch_time / 1 det_loss / 2 det_acc / 3 cap_loss / 4 top5 / 5 gate_mean
        # Batch count over three phases may exceed the buffer, so writes wrap by row
        # and the print window keeps only the latest print_freq entries.
        self.hist = np.zeros((max(args.num_epochs * 2 * len(self.train_loader), 1), 6))
        self.recent_hist = collections.deque(maxlen=max(args.print_freq, 1))
        # Epochs
        self.evaluator = Evaluator(num_class=2)
        self.best_epoch = 0

    def _save_top_k_checkpoint(self, mode: str, iou_score: float, bleu4_score: float, state: dict, epoch: int):
        """
        Save the top-K checkpoints to the matching folder and drop the worst one.
        :param mode: 'detection' / 'caption' / 'comprehensive'
        :param iou_score: change IoU
        :param bleu4_score: BLEU-4
        :param state: model state dict
        :param epoch: current epoch
        """
        # Numerical guard: a nan-contaminated checkpoint saved as "best" would
        # break every later resume, so scan all float tensors before saving.
        bad_names = []
        for k, v in state.items():
            if isinstance(v, dict):
                for n, t in v.items():
                    if torch.is_tensor(t) and t.is_floating_point() \
                            and not bool(torch.isfinite(t).all()):
                        bad_names.append('%s/%s' % (k, n))
        if bad_names:
            print_log('WARN: epoch %d weights contain nan/inf (%s ... %d tensors), skip saving to %s'
                      % (epoch, ', '.join(bad_names[:3]), len(bad_names), mode), self.log)
            return

        if mode == 'detection':
            save_dir = self.det_save_dir
            ckpt_list = self.det_ckpt_list
            sort_score = iou_score  # keep the best IoU
        elif mode == 'caption':
            save_dir = self.cap_save_dir
            ckpt_list = self.cap_ckpt_list
            sort_score = bleu4_score  # keep the best BLEU-4
        elif mode == 'comprehensive':
            save_dir = self.comp_save_dir
            ckpt_list = self.comp_ckpt_list
            sort_score = iou_score + bleu4_score  # keep the best sum
        else:
            raise ValueError(f"Unsupported mode: {mode}, choose from 'detection', 'caption', 'comprehensive'")

        # file name carries both metrics for quick inspection
        file_name = f'epoch{epoch}_IoU_Change_{iou_score:.6f}_Bleu4_{bleu4_score:.6f}.pth'
        save_path = os.path.join(save_dir, file_name)

        # save model
        torch.save(state, save_path)

        # rank by score, keep descending
        ckpt_list.append((sort_score, save_path))
        ckpt_list.sort(key=lambda x: x[0], reverse=True)

        # drop the lowest score when over the limit
        if len(ckpt_list) > self.max_ckpt_keep:
            _, remove_path = ckpt_list.pop()
            if os.path.exists(remove_path):
                os.remove(remove_path)

        # write back
        if mode == 'detection':
            self.det_ckpt_list = ckpt_list
        elif mode == 'caption':
            self.cap_ckpt_list = ckpt_list
        elif mode == 'comprehensive':
            self.comp_ckpt_list = ckpt_list

    def build_model(self):
        args = self.args
        if args.train_stage == 's1':
            self.encoder = Encoder(args.network)
            self.encoder.fine_tune(args.fine_tune_encoder)
            self.encoder_trans = AttentiveEncoder(train_stage=args.train_stage, n_layers=args.n_layers,
                                                  feature_size=[args.feat_size, args.feat_size, args.encoder_dim],
                                                  heads=args.n_heads)
            self.decoder = DecoderTransformer(encoder_dim=args.encoder_dim, feature_dim=args.feature_dim,
                                              vocab_size=len(self.word_vocab), max_lengths=args.max_length,
                                              word_vocab=self.word_vocab, n_head=args.n_heads,
                                              n_layers=args.decoder_n_layers, dropout=args.dropout,
                                              num_prototypes=args.num_prototypes,
                                              cd_feat_dim=self.encoder_trans.cd_feature_dim)
            fine_tune_capdecoder = True
        elif args.train_stage == 's2' and args.checkpoint is not None:
            # build the model first, then load weights
            self.encoder = Encoder(args.network)
            self.encoder.fine_tune(args.fine_tune_encoder)
            self.encoder_trans = AttentiveEncoder(train_stage=args.train_stage, n_layers=args.n_layers,
                                                  feature_size=[args.feat_size, args.feat_size, args.encoder_dim],
                                                  heads=args.n_heads)
            self.decoder = DecoderTransformer(encoder_dim=args.encoder_dim, feature_dim=args.feature_dim,
                                              vocab_size=len(self.word_vocab), max_lengths=args.max_length,
                                              word_vocab=self.word_vocab, n_head=args.n_heads,
                                              n_layers=args.decoder_n_layers, dropout=args.dropout,
                                              num_prototypes=args.num_prototypes,
                                              cd_feat_dim=self.encoder_trans.cd_feature_dim)
            # map_location='cpu' avoids a deserialize error when the GPU id changes;
            # moving to CPU first then .cuda() keeps the numbers identical.
            checkpoint = torch.load(args.checkpoint, map_location='cpu')
            print('Load Model from {}'.format(args.checkpoint))
            # Numerical guard: a nan-contaminated checkpoint would poison every
            # later batch, so scan all float tensors and abort early.
            _bad = []
            for _k, _v in checkpoint.items():
                if not isinstance(_v, dict):
                    continue
                for _n, _t in _v.items():
                    if torch.is_tensor(_t) and _t.is_floating_point() \
                            and not bool(torch.isfinite(_t).all()):
                        _bad.append('%s/%s' % (_k, _n))
            if _bad:
                raise RuntimeError(
                    'checkpoint contains nan/inf and cannot be resumed: %s (%d tensors). '
                    'Use an earlier clean checkpoint.'
                    % (', '.join(_bad[:5]), len(_bad)))
            self.encoder.load_state_dict(checkpoint['encoder_dict'])
            self.encoder_trans.load_state_dict(checkpoint['encoder_trans_dict'], strict=False)
            # semantic modules are new, so old checkpoints lack their weights:
            # strict=False keeps the missing keys at their random init
            missing, unexpected = self.decoder.load_state_dict(checkpoint['decoder_dict'], strict=False)
            if len(missing) > 0:
                print('[decoder] missing keys (newly added, random init): {}'.format(missing))
            if len(unexpected) > 0:
                print('[decoder] unexpected keys: {}'.format(unexpected))

            # load the best history, compatible with old checkpoints
            if 'best_iou_change' in checkpoint:
                self.best_iou_change = checkpoint['best_iou_change']
            elif 'best_miou' in checkpoint:
                self.best_iou_change = checkpoint['best_miou']  # old checkpoint key
            if 'best_bleu4' in checkpoint:
                self.best_bleu4 = checkpoint['best_bleu4']
            if 'best_composite' in checkpoint:
                self.best_composite = checkpoint['best_composite']

            # set which modules are fine-tuned
            args.fine_tune_encoder = False
            self.encoder.fine_tune(args.fine_tune_encoder)
            self.encoder_trans.fine_tune(args.train_goal)
            fine_tune_capdecoder = False if args.train_goal == 0 else True
            self.decoder.fine_tune(fine_tune_capdecoder)
        else:
            raise ValueError('Error: checkpoint is None.')

        # set optimizer
        self.encoder_optimizer = torch.optim.Adam(params=self.encoder.parameters(),
                                                  lr=args.encoder_lr) if args.fine_tune_encoder else None
        self.encoder_trans_optimizer = torch.optim.Adam(
            params=filter(lambda p: p.requires_grad, self.encoder_trans.parameters()),
            lr=args.encoder_lr)

        decoder_trainable = [p for p in self.decoder.parameters() if p.requires_grad]
        self.decoder_optimizer = torch.optim.Adam(
            params=decoder_trainable, lr=args.decoder_lr) if fine_tune_capdecoder else None

        # Move to GPU, if available
        self.encoder = self.encoder.cuda()
        self.encoder_trans = self.encoder_trans.cuda()
        self.decoder = self.decoder.cuda()

        self.encoder_lr_scheduler = torch.optim.lr_scheduler.StepLR(self.encoder_optimizer, step_size=5,
                                                                    gamma=1.0) if args.fine_tune_encoder else None
        self.encoder_trans_lr_scheduler = torch.optim.lr_scheduler.StepLR(self.encoder_trans_optimizer, step_size=5,
                                                                          gamma=1.0)
        self.decoder_lr_scheduler = torch.optim.lr_scheduler.StepLR(self.decoder_optimizer, step_size=5,
                                                                    gamma=1.0) if fine_tune_capdecoder else None

    def training(self, args, epoch):
        if self.start_train_goal != 2:
            self.encoder.train()
            self.encoder_trans.train()
            self.decoder.train()  # train mode (dropout and batchnorm is used)
        else:
            if self.args.train_goal == 2:
                self.encoder.train()
                self.encoder_trans.train()
                self.decoder.train()  # train mode (dropout and batchnorm is used)
            elif self.args.train_goal == 1:
                self.encoder.eval()
                self.encoder_trans.fine_tune(self.args.train_goal)
                self.decoder.train()
            else:
                self.encoder.eval()
                self.encoder_trans.fine_tune(self.args.train_goal)
                self.decoder.eval()

        if self.decoder_optimizer is not None:
            self.decoder_optimizer.zero_grad()
        self.encoder_trans_optimizer.zero_grad()
        if self.encoder_optimizer is not None:
            self.encoder_optimizer.zero_grad()

        for id, (imgA, imgB, seg_label, _, _, token, token_len, _) in enumerate(self.train_loader):
            start_time = time.time()
            accum_steps = 64 // args.train_batchsize
            # Move to GPU, if available
            imgA = imgA.cuda()
            imgB = imgB.cuda()
            seg_label = seg_label.cuda()
            token = token.squeeze(1).cuda()
            token_len = token_len.cuda()

            # Forward prop.
            feat1, feat2 = self.encoder(imgA, imgB)
            feat1, feat2, seg_pre, cd_feature = self.encoder_trans(feat1, feat2)

            # which branches are supervised in this phase
            det_needed = self.args.train_goal in (0, 2)
            cap_needed = self.args.train_goal in (1, 2)

            # ============================================================
            # CC branch forward: change token prefix guidance
            #   (train_goal=2 also yields H_cc for the semantic path)
            # ============================================================
            scores, targets, cap_loss, caption_hidden = None, None, None, None
            if cap_needed:
                scores, caps_sorted, decode_lengths, sort_ind, caption_hidden = self.decoder(
                    feat1, feat2, token, token_len, cd_feat=cd_feature, seg_logits=seg_pre)
                # Since we decoded starting with <start>, the targets are all words after <start>, up to <end>
                targets = caps_sorted[:, 1:]
                scores = pack_padded_sequence(scores, decode_lengths, batch_first=True).data
                targets = pack_padded_sequence(targets, decode_lengths, batch_first=True).data
                # Calculate loss
                cap_loss = self.criterion_cap(scores, targets.to(torch.int64))
            elif det_needed:
                # detection-only phase: CC branch is frozen, teacher forcing gives H_cc
                # without gradients (the caption branch acts as an offline semantic encoder)
                with torch.no_grad():
                    caption_hidden, _ = self.decoder.encode_caption(
                        feat1, feat2, token, cd_feat=cd_feature, seg_logits=seg_pre)

            # ============================================================
            # CC -> CD main path: gated semantic fusion, then re-predict the mask
            #   H_cc -> Z_sem -> R -> G -> F_fused -> M'
            #   Only one path is kept: semantics must pass through the re-predicted
            #   mask to reach the detection loss, so a mismatched gate closes by itself.
            # ============================================================
            seg_out = seg_pre
            gate_mean = 0.0
            if det_needed:
                caption_valid = self.decoder.caption_valid_mask(token)
                # H_cc -> semantic prototypes -> full-image semantic reference R
                sem_ref = self.decoder.build_semantics(caption_hidden, caption_valid, cd_feature)
                seg_fused, _, gate = self.encoder_trans.fuse_and_predict(cd_feature, sem_ref)
                seg_out = seg_fused
                gate_mean = float(gate.detach().mean())

            det_loss = self.criterion_det(seg_out, seg_label.to(torch.int64))

            det_loss_raw = det_loss.detach()
            cap_loss_raw = cap_loss.detach() if cap_loss is not None else None

            if self.args.train_goal == 0:
                loss = det_loss
            elif self.args.train_goal == 1:
                loss = cap_loss
            else:
                if args.train_stage == 's1':
                    det_loss = det_loss / det_loss.detach().clamp_min(1e-6)
                    cap_loss = cap_loss / cap_loss.detach().clamp_min(1e-6)
                loss = det_loss + cap_loss

            if not torch.isfinite(loss.detach()).all():
                if self.decoder_optimizer is not None:
                    self.decoder_optimizer.zero_grad()
                self.encoder_trans_optimizer.zero_grad()
                if self.encoder_optimizer is not None:
                    self.encoder_optimizer.zero_grad()
                self.nan_skip_count += 1
                if self.nan_skip_count <= 5 or self.nan_skip_count % 50 == 0:
                    print_log('WARN: non-finite loss at step {0} (det={1} cap={2}), skipped; total {3}'
                              .format(id + 1, float(det_loss_raw), float(cap_loss_raw)
                                      if cap_loss_raw is not None else float('nan'),
                                      self.nan_skip_count), self.log)
                continue

            # Back prop.
            loss = loss / accum_steps
            loss.backward()

            # Clip gradients
            if args.grad_clip is not None:
                torch.nn.utils.clip_grad_value_(self.decoder.parameters(), args.grad_clip)
                torch.nn.utils.clip_grad_value_(self.encoder_trans.parameters(), args.grad_clip)
                if self.encoder_optimizer is not None:
                    torch.nn.utils.clip_grad_value_(self.encoder.parameters(), args.grad_clip)

            # Update weights
            if (id + 1) % accum_steps == 0 or (id + 1) == len(self.train_loader):
                # Numerical guard: a finite loss can still produce nan/inf grads,
                # which would be written into the weights permanently, so skip the step.
                bad_grad = False
                for _opt in (self.decoder_optimizer, self.encoder_trans_optimizer,
                             self.encoder_optimizer):
                    if _opt is None:
                        continue
                    for _pg in _opt.param_groups:
                        for _p in _pg['params']:
                            if _p.grad is not None and not bool(torch.isfinite(_p.grad).all()):
                                bad_grad = True
                                break
                        if bad_grad:
                            break
                    if bad_grad:
                        break
                if bad_grad:
                    for _opt in (self.decoder_optimizer, self.encoder_trans_optimizer,
                                 self.encoder_optimizer):
                        if _opt is not None:
                            _opt.zero_grad()
                    self.nan_skip_count += 1
                    if self.nan_skip_count <= 5 or self.nan_skip_count % 50 == 0:
                        print_log('WARN: non-finite grad at step {0}, skipped the update; total {1}'
                                  .format(id + 1, self.nan_skip_count), self.log)
                    continue

                if self.decoder_optimizer is not None:
                    self.decoder_optimizer.step()
                self.encoder_trans_optimizer.step()
                if self.encoder_optimizer is not None:
                    self.encoder_optimizer.step()

                # Adjust learning rate
                if self.decoder_lr_scheduler is not None:
                    self.decoder_lr_scheduler.step()
                self.encoder_trans_lr_scheduler.step()
                if self.encoder_lr_scheduler is not None:
                    self.encoder_lr_scheduler.step()

                if self.decoder_optimizer is not None:
                    self.decoder_optimizer.zero_grad()
                self.encoder_trans_optimizer.zero_grad()
                if self.encoder_optimizer is not None:
                    self.encoder_optimizer.zero_grad()

            # Keep track of metrics (wrapped writes, safe over three phases)
            row = self.index_i % self.hist.shape[0]
            self.hist[row, :] = 0.0
            self.hist[row, 0] = time.time() - start_time  # batch_time
            if det_needed:
                self.hist[row, 1] = float(det_loss_raw)  # raw CE before normalisation
                self.hist[row, 2] = accuracy(seg_out.permute(0, 2, 3, 1).reshape(-1, seg_out.size(1)),
                                             seg_label.reshape(-1), 1)
            if cap_needed:
                self.hist[row, 3] = float(cap_loss_raw)  # raw CE before normalisation
                self.hist[row, 4] = accuracy(scores, targets, 5)  # top5
            self.hist[row, 5] = gate_mean
            self.recent_hist.append(self.hist[row].copy())

            self.index_i += 1

            # Print status
            if self.index_i % args.print_freq == 0:
                h_win = np.stack(list(self.recent_hist), axis=0)
                msg = ('Training Epoch: [{0}][{1}/{2}]\t'
                       'Batch Time: {3:.3f}\t'
                       'Det_Loss: {4:.4f}\t'
                       'Det Acc: {5:.3f}\t'
                       'Cap_loss: {6:.5f}\t'
                       'Text_Top-5 Acc: {7:.3f}'
                       .format(epoch, id, len(self.train_loader),
                               h_win[:, 0].mean() * args.print_freq,
                               h_win[:, 1].mean(),
                               h_win[:, 2].mean(),
                               h_win[:, 3].mean(),
                               h_win[:, 4].mean()))
                # fusion gate mean: how much of the semantic channel is accepted
                if det_needed:
                    msg += '\tFusion Gate: {0:.4f}'.format(h_win[:, 5].mean())
                print_log(msg, self.log)

    # One epoch's validation
    def validation(self, epoch):
        word_vocab = self.word_vocab
        self.decoder.eval()  # eval mode (no dropout or batchnorm)
        self.encoder_trans.eval()
        if self.encoder is not None:
            self.encoder.eval()

        val_start_time = time.time()
        references = list()  # references (true captions) for calculating BLEU-4 score
        hypotheses = list()  # hypotheses (predictions)
        self.evaluator.reset()

        with torch.no_grad():
            # Batches
            for ind, (imgA, imgB, seg_label, token_all, token_all_len, _, _, _) in enumerate(
                    tqdm(self.val_loader, desc='val_' + "EVALUATING AT BEAM SIZE " + str(1))):
                # Move to GPU, if available
                imgA = imgA.cuda()
                imgB = imgB.cuda()
                token_all = token_all.squeeze(0).cuda()

                # Forward prop.
                if self.encoder is not None:
                    feat1, feat2 = self.encoder(imgA, imgB)
                feat1, feat2, seg_pre, cd_feature = self.encoder_trans(feat1, feat2)

                # which branches to evaluate in this phase
                det_eval = (self.args.train_goal != 1) or (self.start_train_goal == 2)
                cap_eval = (self.args.train_goal != 0) or (self.start_train_goal == 2)

                # inference must keep the change token prefix, same as training
                seq, caption_hidden, caption_mask = None, None, None
                if cap_eval or det_eval:
                    if det_eval:
                        # H_cc is needed for fusion, so return the generated sequence too
                        seq, caption_hidden, caption_mask = self.decoder.sample(
                            feat1, feat2, k=1, return_hidden=True,
                            cd_feat=cd_feature, seg_logits=seg_pre)
                    else:
                        seq = self.decoder.sample(feat1, feat2, k=1,
                                                  cd_feat=cd_feature, seg_logits=seg_pre)

                # CC -> CD: re-predict the mask from the generated description
                seg_out = seg_pre
                if det_eval and caption_hidden is not None:
                    sem_ref = self.decoder.build_semantics(caption_hidden, caption_mask, cd_feature)
                    seg_out, _, _ = self.encoder_trans.fuse_and_predict(cd_feature, sem_ref)

                # for segmentation
                if det_eval:
                    pred_seg = seg_out.data.cpu().numpy()
                    seg_label = seg_label.cpu().numpy()
                    pred_seg = np.argmax(pred_seg, axis=1)
                    # Add batch sample into evaluator
                    self.evaluator.add_batch(seg_label, pred_seg)

                # for captioning
                if cap_eval:
                    img_token = token_all.tolist()
                    img_tokens = list(map(lambda c: [w for w in c if
                                                     w not in {word_vocab['<START>'], word_vocab['<END>'],
                                                               word_vocab['<NULL>']}],
                                          img_token))  # remove <start> and pads
                    references.append(img_tokens)
                    pred_seq = [w for w in seq if
                                w not in {word_vocab['<START>'], word_vocab['<END>'], word_vocab['<NULL>']}]
                    hypotheses.append(pred_seq)
                    assert len(references) == len(hypotheses)

            val_time = time.time() - val_start_time

            # ========== detection metrics ==========
            if self.args.train_goal != 1 or self.start_train_goal == 2:
                Acc_seg = self.evaluator.Pixel_Accuracy()
                Acc_class_seg = self.evaluator.Pixel_Accuracy_Class()
                mIoU_seg, _ = self.evaluator.Mean_Intersection_over_Union()
                FWIoU_seg = self.evaluator.Frequency_Weighted_Intersection_over_Union()

                conf_mat = self.evaluator.confusion_matrix
                IoU = np.diag(conf_mat) / (conf_mat.sum(axis=1) + conf_mat.sum(axis=0) - np.diag(conf_mat) + 1e-10)

                tp = conf_mat[1, 1]
                fp = conf_mat[0, 1]
                fn = conf_mat[1, 0]
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

                print_log(
                    '\nDetection_Validation:\n'
                    'Acc_seg: {0:.5f}\tAcc_class_seg: {1:.5f}\tmIoU_seg: {2:.5f}\tFWIoU_seg: {3:.5f}\t'
                        .format(Acc_seg, Acc_class_seg, mIoU_seg, FWIoU_seg), self.log)
                print_log(f'IoU_Background: {IoU[0]:.6f}\tIoU_Change: {IoU[1]:.6f}', self.log)
                print_log(f'Precision_Change: {precision:.6f}\tRecall_Change: {recall:.6f}\tF1_Change: {f1:.6f}', self.log)

            # ========== caption metrics ==========
            if self.args.train_goal != 0 or self.start_train_goal == 2:
                score_dict = get_eval_score(references, hypotheses)
                Bleu_1 = score_dict['Bleu_1']
                Bleu_2 = score_dict['Bleu_2']
                Bleu_3 = score_dict['Bleu_3']
                Bleu_4 = score_dict['Bleu_4']
                Meteor = score_dict['METEOR']
                Rouge = score_dict['ROUGE_L']
                Cider = score_dict['CIDEr']

                print_log('Captioning_Validation:\n'
                          'Time: {0:.3f}\tBLEU-1: {1:.5f}\tBLEU-2: {2:.5f}\tBLEU-3: {3:.5f}\t'
                          'BLEU-4: {4:.5f}\tMeteor: {5:.5f}\tRouge: {6:.5f}\tCider: {7:.5f}\t'
                          .format(val_time, Bleu_1, Bleu_2, Bleu_3, Bleu_4, Meteor, Rouge, Cider), self.log)

        # ========== metric defaults ==========
        iou_change = 0.0
        bleu4 = 0.0

        # ========== 1. best detection ==========
        if self.args.train_goal != 1 or self.start_train_goal == 2:
            iou_change = IoU[1]
            if IoU[1] > self.best_iou_change:
                self.best_iou_change = IoU[1]
                self.no_improve_det = 0
                self.best_epoch = epoch
                print_log(f'==> New best detection IoU_Change: {self.best_iou_change:.6f}, saving to best_detection/', self.log)
            else:
                self.no_improve_det += 1

        # ========== 2. best caption ==========
        if self.args.train_goal != 0 or self.start_train_goal == 2:
            bleu4 = Bleu_4
            if Bleu_4 > self.best_bleu4:
                self.best_bleu4 = Bleu_4
                self.no_improve_cap = 0
                self.best_epoch = epoch
                print_log(f'==> New best caption BLEU-4: {self.best_bleu4:.6f}, saving to best_caption/', self.log)
            else:
                self.no_improve_cap += 1

        # ========== 3. model state dict ==========
        state = {
            'encoder_dict': self.encoder.state_dict(),
            'encoder_trans_dict': self.encoder_trans.state_dict(),
            'decoder_dict': self.decoder.state_dict(),
            'epoch': epoch,
            'best_iou_change': self.best_iou_change,
            'best_bleu4': self.best_bleu4,
            'best_composite': self.best_composite
        }

        # ========== 4. save per-task best models ==========
        if self.args.train_goal != 1 or self.start_train_goal == 2:
            if iou_change == self.best_iou_change:
                self._save_top_k_checkpoint(
                    mode='detection',
                    iou_score=iou_change,
                    bleu4_score=bleu4,
                    state=state,
                    epoch=epoch
                )
        if self.args.train_goal != 0 or self.start_train_goal == 2:
            if bleu4 == self.best_bleu4:
                self._save_top_k_checkpoint(
                    mode='caption',
                    iou_score=iou_change,
                    bleu4_score=bleu4,
                    state=state,
                    epoch=epoch
                )

        # ========== 5. best composite (IoU + BLEU-4) ==========
        if (self.args.train_goal != 1 or self.start_train_goal == 2) and (self.args.train_goal != 0 or self.start_train_goal == 2):
            composite_score = iou_change + bleu4
            if composite_score > self.best_composite:
                self.best_composite = composite_score
                self.no_improve_comp = 0
                print_log(f'==> New best composite score: {self.best_composite:.6f}, saving to best_comprehensive/', self.log)
                self._save_top_k_checkpoint(
                    mode='comprehensive',
                    iou_score=iou_change,
                    bleu4_score=bleu4,
                    state=state,
                    epoch=epoch
                )
            else:
                self.no_improve_comp += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Remote_Sensing_Image_Change_Interpretation')
    # Data parameters
    parser.add_argument('--sys', default='win', help='system win or linux')
    parser.add_argument('--data_folder', default='D:\ZJQ\GloSAR', help='folder with data files')
    parser.add_argument('--list_path', default='D:\ZJQ\GLOSAR-main\GLOSAR\data\GloSAR/',
                        help='path of the data lists')
    parser.add_argument('--token_folder', default='./data/GloSAR/tokens/', help='folder with token files')
    parser.add_argument('--vocab_file', default='vocab', help='path of the data lists')
    parser.add_argument('--max_length', type=int, default=80, help='path of the data lists')
    parser.add_argument('--allow_unk', type=int, default=1, help='if unknown token is allowed')
    parser.add_argument('--data_name', default="LEVIR_MCI", help='base name shared by data files.')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU id used by this process')
    parser.add_argument('--checkpoint', default=None,
                        help='path to checkpoint from stage s1, assert not None when train_stage=s2')
    parser.add_argument('--print_freq', type=int, default=100, help='print training/validation stats every __ batches')
    # Training parameters
    parser.add_argument('--train_goal', type=int, default=2, help='0:det; 1:cap; 2:two tasks')
    parser.add_argument('--train_stage', default='s1', help='s1: pretrain backbone under two loss;'
                                                            ' s2: train two branch respectively')
    parser.add_argument('--fine_tune_encoder', type=bool, default=True, help='whether fine-tune encoder or not')
    parser.add_argument('--train_batchsize', type=int, default=32, help='batch_size for training')
    parser.add_argument('--num_epochs', type=int, default=250,
                        help='number of epochs to train for (if early stopping is not triggered).')
    parser.add_argument('--workers', type=int, default=0, help='for data-loading')
    parser.add_argument('--encoder_lr', type=float, default=1e-4, help='learning rate for encoder if fine-tuning.')
    parser.add_argument('--decoder_lr', type=float, default=1e-4, help='learning rate for decoder.')
    parser.add_argument('--grad_clip', type=float, default=None, help='clip gradients at an absolute value of.')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    # Validation
    parser.add_argument('--val_batchsize', type=int, default=1, help='batch_size for validation')
    parser.add_argument('--savepath', default="./models_GLOSAR/")
    # backbone parameters
    parser.add_argument('--network', default='segformer-mit_b1', help='define the backbone encoder to extract features')
    parser.add_argument('--encoder_dim', type=int, default=512,
                        help='the dimension of extracted features using backbone ')
    parser.add_argument('--feat_size', type=int, default=8,help='SegFormer')
    # Model parameters
    parser.add_argument('--n_heads', type=int, default=8, help='Multi-head attention in Transformer.')
    parser.add_argument('--n_layers', type=int, default=3, help='Number of layers in AttentionEncoder.')
    parser.add_argument('--decoder_n_layers', type=int, default=1)
    parser.add_argument('--feature_dim', type=int, default=512, help='embedding dimension')
    parser.add_argument('--num_prototypes', type=int, default=16, help='number of semantic prototypes K')
    args = parser.parse_args()

    # ------------------------------------------------------------
    # GPU selection: every bare .cuda() call uses the current device
    # ------------------------------------------------------------
    if torch.cuda.is_available():
        avail = torch.cuda.device_count()
        if not 0 <= args.gpu_id < avail:
            raise ValueError(
                f'gpu_id={args.gpu_id} is out of range, {avail} visible devices'
            )
        torch.cuda.set_device(args.gpu_id)
        props = torch.cuda.get_device_properties(args.gpu_id)
        print('Using GPU: cuda:{} = {} ({} GiB)'.format(
            args.gpu_id, torch.cuda.get_device_name(args.gpu_id),
            props.total_memory // (1024 ** 3)))
    else:
        print('CUDA not available: running on CPU (check driver/device setup)')

    trainer = Trainer(args)
    print('Starting Epoch:', trainer.start_epoch)
    print('Total Epoches:', trainer.args.num_epochs)

    if args.train_goal == 2:
        # three phases: joint -> caption finetune -> detection finetune
        for phase_idx, goal in enumerate([2, 1, 0]):
            print_log(f'\n{"=" * 60}', trainer.log)
            print_log(
                f'Phase {phase_idx + 1}: train_goal = {goal} ({"Joint" if goal == 2 else "Caption" if goal == 1 else "Detection"})',
                trainer.log)
            print_log(f'{"=" * 60}\n', trainer.log)
            trainer.args.train_goal = goal

            # reset early stopping counters per phase
            trainer.no_improve_det = 0
            trainer.no_improve_cap = 0
            trainer.no_improve_comp = 0
            trainer.start_epoch = 0

            if goal == 2:
                # phase 1: joint training (s1), patience=10
                trainer.args.train_stage = 's1'
                trainer.args.checkpoint = None
                trainer.build_model()
                patience = 10
                for epoch in range(trainer.start_epoch, trainer.args.num_epochs):
                    trainer.training(trainer.args, epoch)
                    trainer.validation(epoch)
                    # stop when all three metrics stall
                    if trainer.no_improve_det >= patience and trainer.no_improve_cap >= patience and trainer.no_improve_comp >= patience:
                        print_log(
                            f'\nEarly stopping at epoch {epoch}! All three metrics no improvement for {patience} epochs.',
                            trainer.log)
                        break
            else:
                # phase 2/3: single-task finetune (s2), patience=5
                trainer.args.train_stage = 's2'
                # phase 2 loads the best caption model, phase 3 the best detection model
                if goal == 1:
                    if len(trainer.cap_ckpt_list) == 0:
                        print_log('No caption checkpoint found, skip this phase.', trainer.log)
                        continue
                    trainer.args.checkpoint = trainer.cap_ckpt_list[0][1]
                    patience = 5
                else:  # goal == 0
                    if len(trainer.det_ckpt_list) == 0:
                        print_log('No detection checkpoint found, skip this phase.', trainer.log)
                        continue
                    trainer.args.checkpoint = trainer.det_ckpt_list[0][1]
                    patience = 5

                trainer.build_model()
                for epoch in range(trainer.start_epoch, trainer.args.num_epochs):
                    trainer.training(trainer.args, epoch)
                    trainer.validation(epoch)
                    # early stopping on the matching metric only
                    if goal == 1 and trainer.no_improve_cap >= patience:
                        print_log(
                            f'\nEarly stopping at epoch {epoch}! Caption metric no improvement for {patience} epochs.',
                            trainer.log)
                        break
                    if goal == 0 and trainer.no_improve_det >= patience:
                        print_log(
                            f'\nEarly stopping at epoch {epoch}! Detection metric no improvement for {patience} epochs.',
                            trainer.log)
                        break
    else:
        for epoch in range(trainer.start_epoch, trainer.args.num_epochs):
            trainer.training(trainer.args, epoch)
            trainer.validation(epoch)
