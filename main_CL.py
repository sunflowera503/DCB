import torch
import numpy as np
from tqdm import tqdm
import random
import scipy
from copy import deepcopy


from src.memory import ner_instance_sampling_balanced, icner_instance_sampling_balanced
from src.utils import *
from src.dataloader import *
from src.trainer import *
from src.model import *
from src.config import *

import time

def main_cl(params):
    # ===========================================================================
    # Using Fixed Random Seed
    if params.seed:
        random.seed(params.seed)
        np.random.seed(params.seed)
        torch.manual_seed(params.seed)
        torch.cuda.manual_seed(params.seed)
        torch.backends.cudnn.deterministic = True

    # Initialize Experiment
    logger = init_experiment(params, logger_filename=params.logger_filename)
    logger.info(params.__dict__)

    # Set domain name
    domain_name = os.path.basename(params.data_path[0])
    if domain_name == '':
        # Remove the final char '\' in the path
        domain_name = os.path.basename(params.data_path[0][:-1])


    ner_dataloader = NER_dataloader(data_path=params.data_path,
                                    domain_name=domain_name,
                                    batch_size=params.batch_size,
                                    entity_list=params.entity_list,
                                    n_samples=params.n_samples,
                                    is_filter_O=params.is_filter_O,
                                    schema=params.schema,
                                    is_load_disjoin_train=params.is_load_disjoin_train)

    label_list = ner_dataloader.label_list
    entity_list = ner_dataloader.entity_list
    num_classes_all = len(ner_dataloader.entity_list)
    pad_token_id = ner_dataloader.auto_tokenizer.pad_token_id  #
    class_per_entity = len(params.schema) - 1  # 2

    label2idx = {'O': 0}
    for st in label_list:
        if st not in label2idx:
            label2idx[st] = len(label2idx)
    idx2label = {value: key for key, value in label2idx.items()}
    streams_indexed = [label2idx[st] for st in label_list]

    # Initialize the model for the first group of classes
    if params.model_name in ['bert-base-cased', 'roberta-base', 'bert-base-chinese']:
        # BERT-based NER Tagger
        model = BertTagger(output_dim=(1 + class_per_entity * params.nb_class_fg), params=params)
    else:
        raise Exception('model name %s is invalid' % params.model_name)

    model.cuda()
    trainer = BaseTrainer(params, model, label_list)
    trainer.pad_token_id = pad_token_id

    # ===========================================================================
    # Start training
    total_iter = int((num_classes_all - params.nb_class_fg) / params.nb_class_pg) + 1
    assert (num_classes_all - params.nb_class_fg) % params.nb_class_pg == 0, "Invalid class number!"

    trainer.inital_nb_classes = 1 + class_per_entity * params.nb_class_fg
    trainer.nb_classes = num_classes_all * class_per_entity + 1
    trainer.classes = []
    trainer.groups = [params.nb_class_fg * class_per_entity + 1] + [params.nb_class_pg * class_per_entity] * (
                total_iter - 1)

    entitys_per_stages = []



    entitys_per_stages.append(entity_list[:params.nb_class_fg])


    remaining_types = entity_list[params.nb_class_fg:]
    num_incremental_stages = len(remaining_types) // params.nb_class_pg


    for i in range(num_incremental_stages):
        start = i * params.nb_class_pg
        end = start + params.nb_class_pg
        entitys_per_stages.append(remaining_types[start:end])


    for iteration in range(total_iter):

        trainer.step = iteration
        logger.info("=========================================================")
        logger.info("Beggin training the %d-th iter (total %d iters)" % (iteration + 1,
                                                                         total_iter))
        logger.info("=========================================================")

        best_model_ckpt_name = "best_finetune_domain_%s_iteration_%d.pth" % (
            domain_name,
            iteration)
        best_model_ckpt_path = os.path.join(
            params.dump_path,
            best_model_ckpt_name
        )  # ./experiments/exp_name/exp_id/best_model_ckpt_name

        if params.is_load_common_first_model:  # True

            common_first_model_ckpt_name = "best_finetune_domain_%s_iteration_%d_fg_%d.pth" % (
                domain_name,
                iteration,
                params.nb_class_fg)
            common_first_model_ckpth_path = os.path.join(
                os.path.dirname(os.path.dirname(params.dump_path)),
                common_first_model_ckpt_name
            )


            # Initialize a new model
        if params.is_from_scratch or iteration == 0:
            # Initialize the model for the first group of classes
            if params.model_name in ['bert-base-cased', 'roberta-base', 'bert-base-chinese']:
                # BERT-based NER Tagger
                model = BertTagger(
                    output_dim=(1 + class_per_entity * (params.nb_class_fg + iteration * params.nb_class_pg)),
                    params=params)
            else:
                raise Exception('model name %s is invalid' % params.model_name)
            trainer.model = model
            trainer.model.cuda()

            trainer.refer_model = None
            hidden_dim = trainer.model.classifier.hidden_dim  # 768
            output_dim = trainer.model.classifier.output_dim  # curr_entity*2 + 1
            logger.info("hidden_dim=%d, output_dim=%d" % (hidden_dim, output_dim))

        # Update the architecture of the classifier
        elif iteration == 1:
            trainer.refer_model = deepcopy(trainer.model)  # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim = trainer.model.classifier.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d" % (
                hidden_dim,
                output_dim,
                class_per_entity * params.nb_class_pg))
            new_fc = SplitCosineLinear(hidden_dim, output_dim, class_per_entity * params.nb_class_pg)

            new_fc.fc0.weight.data = trainer.model.classifier.weight.data[:1]  # for O class
            new_fc.fc1.weight.data = trainer.model.classifier.weight.data[1:]  # for old class
            new_fc.sigma.data = trainer.model.classifier.sigma.data

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        else:
            trainer.refer_model = deepcopy(trainer.model)  # old model
            trainer.refer_model.eval()
            # Change model classifier
            hidden_dim = trainer.model.classifier.hidden_dim
            output_dim1 = trainer.model.classifier.fc1.output_dim
            output_dim2 = trainer.model.classifier.fc2.output_dim
            logger.info("hidden_dim=%d, old_output_dim=%d, new_output_dim=%d" % (
                hidden_dim,
                1 + output_dim1 + output_dim2,
                class_per_entity * params.nb_class_pg))
            new_fc = SplitCosineLinear(hidden_dim, 1 + output_dim1 + output_dim2, class_per_entity * params.nb_class_pg)

            new_fc.fc0.weight.data = trainer.model.classifier.fc0.weight.data  # for O classes
            new_fc.fc1.weight.data[:output_dim1] = trainer.model.classifier.fc1.weight.data
            new_fc.fc1.weight.data[output_dim1:] = trainer.model.classifier.fc2.weight.data
            new_fc.sigma.data = trainer.model.classifier.sigma.data

            trainer.model.classifier = new_fc
            trainer.model.cuda()

        # Update entity list and label list
        if iteration == 0:
            new_entity_list = ner_dataloader.entity_list[:params.nb_class_fg]
            all_seen_entity_list = ner_dataloader.entity_list[:params.nb_class_fg]
        else:
            new_entity_list = ner_dataloader.entity_list[ \
                              params.nb_class_fg + (iteration - 1) * params.nb_class_pg
                              :params.nb_class_fg + iteration * params.nb_class_pg]
            all_seen_entity_list = ner_dataloader.entity_list[ \
                                   :params.nb_class_fg + iteration * params.nb_class_pg]

        num_classes_new = 1 + class_per_entity * len(all_seen_entity_list)
        if iteration > 0:
            num_classes_old = num_classes_new - class_per_entity * len(new_entity_list)
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity * len(new_entity_list)
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)
        else:
            num_classes_old = 0  # 第一个任务 旧标签数量为0
            trainer.old_classes = num_classes_old
            trainer.nb_new_classes = class_per_entity * len(new_entity_list) + 1
            trainer.nb_current_classes = num_classes_new
            trainer.classes.append(trainer.nb_new_classes)

        new_classes_list = list(range(num_classes_old, num_classes_new))
        logger.info("All seen entity types = %s" % str(all_seen_entity_list))
        logger.info("New entity types = %s" % str(new_entity_list))


        dataloader_train, dataloader_dev = ner_dataloader.get_dataloader(
            iteration=iteration,
            old_model=trainer.refer_model,
            first_N_classes=-1,
            select_entity_list=new_entity_list,
            phase=['train', 'dev'],
            is_filter_O=params.is_filter_O,
            reserved_ratio=params.reserved_ratio)




        dataloader_dev_cumul, dataloader_test_cumul = ner_dataloader.get_dataloader(
            first_N_classes=len(all_seen_entity_list),
            select_entity_list=[],
            phase=['dev', 'test'],
            is_filter_O=False)

        if iteration == 0:
            # build scheduler and optimizer
            trainer.optimizer = torch.optim.SGD(trainer.model.parameters(),
                                                lr=trainer.lr,
                                                momentum=trainer.mu,
                                                weight_decay=trainer.weight_decay)

            trainer.scheduler = torch.optim.lr_scheduler.MultiStepLR(trainer.optimizer,
                                                                     milestones=eval(params.schedule),
                                                                     gamma=params.gamma)

        else:
            # iteration>0
            # Update optimizer and scheduler: Fix the embedding of old classes
            if params.is_fix_trained_classifier:
                # if fix the O classifier
                if params.is_unfix_O_classifier:  # False
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                         trainer.model.parameters())
                    tg_params = [{'params': base_params, 'lr': float(params.stable_lr),
                                  'weight_decay': float(params.weight_decay)}, \
                                 {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0.,
                                  'weight_decay': 0.}]
                else:
                    ignored_params = list(map(id, trainer.model.classifier.fc1.parameters())) + \
                                     list(map(id, trainer.model.classifier.fc0.parameters()))
                    base_params = filter(lambda p: id(p) not in ignored_params, \
                                         trainer.model.parameters())
                    tg_params = [{'params': base_params, 'lr': float(params.stable_lr),
                                  'weight_decay': float(params.weight_decay)}, \
                                 {'params': trainer.model.classifier.fc0.parameters(), 'lr': 0.,
                                  'weight_decay': 0.}, \
                                 {'params': trainer.model.classifier.fc1.parameters(), 'lr': 0.,
                                  'weight_decay': 0.}]
            else:
                tg_params = [{'params': trainer.model.parameters(), 'lr': float(params.stable_lr),
                              'weight_decay': float(params.weight_decay)}]
            trainer.optimizer = torch.optim.SGD(tg_params,
                                                momentum=params.mu)
            # last_epoch_or_step = last_global_step if params.is_train_by_steps \
            #                                     else last_global_epoch
            trainer.scheduler = None

        # Scaling the weights in the new classifier(imprint)
        if iteration > 0 and params.is_rescale_new_weight and (not params.is_from_scratch):  # True
            # (1) compute the average norm of old embdding
            old_embedding_norm = trainer.model.classifier.fc1.weight.data.norm(dim=1, keepdim=True)
            average_old_embedding_norm = torch.mean(old_embedding_norm, dim=0).cpu().type(torch.DoubleTensor)
            # (2) compute class centers for each new classes (B-/I-)
            class_center_matrix = compute_class_feature_center(dataloader_dev,
                                                               feature_model=trainer.model.encoder,
                                                               select_class_indexes=new_classes_list,
                                                               is_normalize=True,
                                                               is_return_flatten_feat_and_Y=False)
            # (3) rescale the norm for each classes (each row)
            rescale_weight_matrix = F.normalize(class_center_matrix, p=2, dim=-1) * average_old_embedding_norm
            nan_pos_list = torch.where(torch.isnan(rescale_weight_matrix[:, 0]))[0]
            for nan_pos in nan_pos_list:
                assert nan_pos % 2 == 1, "Entity not appear in dataloader!!!"
                # replace the weight of I- with B-
                rescale_weight_matrix[nan_pos] = rescale_weight_matrix[nan_pos - 1].clone()
            trainer.model.classifier.fc2.weight.data = rescale_weight_matrix.type(torch.FloatTensor).cuda()

        # Init training variables
        if iteration == 0 and params.first_training_epochs > 0:
            training_epochs = params.first_training_epochs  # 20
        else:
            training_epochs = params.training_epochs  # 20

        no_improvement_num = 0
        best_f1 = -1
        step = 0
        is_finish = False

        # Reset the training epoch if train by steps
        if params.is_train_by_steps:  # False
            steps_per_epoch = int(len(dataloader_train.dataset) / params.batch_size)
            if iteration == 0 and params.first_training_steps > 0:
                training_epochs = int(params.first_training_steps / steps_per_epoch) + 1
            else:
                training_epochs = int(params.training_steps / steps_per_epoch) + 1

        # Check if checkpoint exists and continal training on that checkpoint
        if params.is_load_ckpt_if_exists:  # True

            if iteration == 0 and params.is_load_common_first_model and os.path.isfile(common_first_model_ckpth_path):
                logger.info("Skip training %d-th iter checkpoint %s exists" % \
                            (iteration + 1, common_first_model_ckpth_path))
                training_epochs = 0
            elif os.path.isfile(best_model_ckpt_path):
                logger.info("Skip training %d-th iter checkpoint %s exists" % \
                            (iteration + 1, best_model_ckpt_path))
                training_epochs = 0

        # Start training the target model
        if trainer.scheduler != None:
            logger.info("Initial lr is %s" % (str(trainer.scheduler.get_last_lr())))




        if iteration > 0:

            icner_instance_sampling_balanced(params, trainer.refer_model, trainer.refer_train_dataloader, iteration,all_seen_entity_list,new_entity_list,entitys_per_stages, idx2label,logger)


        for e in range(1, training_epochs + 1):

            if is_finish:
                break
            logger.info("============== epoch %d ==============" % e)

            loss_list, ce_list, pseudo_loss_list,vanilla_replay_loss_list, rsdk_list = [], [],[], [], []
            #pseudo_ce_loss, vanilla_replay_ce_loss, rsdk_loss
            # average loss
            mean_loss = 0.0
            mean_ce_loss = 0.0
            mean_pseudo_loss = 0.0
            mean_vanilla_replay_loss = 0.0
            mean_rsdk_loss = 0.0


            # training acc
            total_cnt, correct_cnt = 0, 0

            for X, y in dataloader_train:
                if is_finish:
                    break
                # Update the step count
                step += 1

                X, y = X.cuda(), y.cuda()


                # Forward
                trainer.batch_forward(X)

                # Record training accuracy
                mask_O = torch.not_equal(y, ner_dataloader.O_index)
                mask_pad = torch.not_equal(y, pad_token_label_id)
                eval_mask = torch.logical_and(mask_O,
                                              mask_pad)
                predictions = torch.max(trainer.logits, dim=2)[1]
                correct_cnt += int(torch.sum(torch.eq(predictions, y)[eval_mask].float()).item())
                total_cnt += int(torch.sum(eval_mask.float()).item())


                if iteration == 0:
                    ce_loss = trainer.batch_loss(y)
                    ce_list.append(ce_loss)


                if iteration > 0:
                    """
                    2025-10-06
                    实例重放方法
                    损失函数，三部分组成=实例重放交叉熵损失(vanilla_replay_ce_loss)+融合交叉熵损失pseudo_ce_loss+rsdk针对特定区域的损失
                    """
                    #实例重放交叉熵损失
                    #memory_ce_loss = trainer.calculate_memory_replay_loss(iteration,new_entity_list,  all_seen_entity_list)

                    pseudo_ce_loss, vanilla_replay_ce_loss, rsdk_loss = trainer.batch_loss_EIR10_with_sliding_average(iteration,X,y,new_entity_list,all_seen_entity_list,idx2label,label2idx)

                    pseudo_loss_list.append(pseudo_ce_loss)
                    vanilla_replay_loss_list.append(vanilla_replay_ce_loss)
                    rsdk_list.append(rsdk_loss)

                total_loss = trainer.batch_backward()
                loss_list.append(total_loss)
                mean_loss = np.mean(loss_list)

                mean_ce_loss = np.mean(ce_list) if len(ce_list) > 0 else 0

                mean_pseudo_loss = np.mean(pseudo_loss_list) if len(pseudo_loss_list) > 0 else 0
                mean_vanilla_replay_loss = np.mean(vanilla_replay_loss_list) if len(vanilla_replay_loss_list) > 0 else 0
                mean_rsdk_loss = np.mean(rsdk_list) if len(rsdk_list) > 0 else 0



            # Print training information,
            if params.info_per_epochs > 0 and e % params.info_per_epochs == 0:  # params.info_per_epochs=1
                logger.info(
                    "Epoch %d, Step %d: Total_loss=%.3f, CE_loss=%.3f, vanilla_replay_loss=%.3f, pseudo_loss=%.3f,rsdk_loss=%.3f,Training_exact_match=%.2f%%" % (
                        e, step, mean_loss, \
                        mean_ce_loss, mean_vanilla_replay_loss,mean_pseudo_loss,mean_rsdk_loss,
                        correct_cnt / total_cnt * 100
                    ))
            # Update lr + save skpt + do evaluation
            # Update learning rate

            if trainer.scheduler != None:
                old_lr = trainer.scheduler.get_last_lr()
                trainer.scheduler.step()
                new_lr = trainer.scheduler.get_last_lr()
                if old_lr != new_lr:
                    logger.info("Epoch %d, Step %d: lr is %s" % (
                        e, step, str(new_lr)
                    ))
            # Save checkpoint
            if params.save_per_epochs > 0 and e % params.save_per_epochs == 0:  # params.save_per_epochs=0
                trainer.save_model("checkpoint_domain_%s_iteration_%d_epoch_%d.pth" % (
                    domain_name,
                    iteration,
                    e),
                                   path=params.dump_path)
            # For evaluation
            if not params.debug and e % params.evaluate_interval == 0:  # params.debug=False  params.evaluate_interval=1

                f1_dev, ma_f1_dev, f1_dev_each_class = trainer.evaluate(dataloader_dev,
                                                                        each_class=True,
                                                                        entity_order=new_entity_list)
                logger.info("New data: Epoch %d, Step %d: Dev_f1=%.3f, Dev_ma_f1=%.3f, Dev_f1_each_class=%s" % (
                    e, step, f1_dev, ma_f1_dev, str(f1_dev_each_class)
                ))


                if ma_f1_dev > best_f1:
                    logger.info("Find better model!!")
                    best_f1 = ma_f1_dev
                    no_improvement_num = 0
                    if iteration == 0 and params.is_load_common_first_model:
                        # base model
                        trainer.save_model(common_first_model_ckpt_name,
                                           path=os.path.dirname(os.path.dirname(params.dump_path)))
                    else:
                        trainer.save_model(best_model_ckpt_name, path=params.dump_path)
                else:
                    no_improvement_num += 1
                    logger.info("No better model is found (%d/%d)" % (no_improvement_num, params.early_stop))
                if no_improvement_num >= params.early_stop:
                    logger.info("Stop training because no better model is found!!!")
                    is_finish = True

        logger.info("Finish training ...")



        # ===========================================================================
        # testing
        if params.debug:  # False
            logger.info("Skip testing for debug...")
            continue


        if iteration == 0 and params.is_load_common_first_model:
            trainer.load_model(common_first_model_ckpt_name, path=os.path.dirname(os.path.dirname(params.dump_path)))
        else:
            trainer.load_model(best_model_ckpt_name, path=params.dump_path)
        trainer.model.cuda()

        # testing
        logger.info("Testing...")

        f1_test_cumul, ma_f1_test_cumul, f1_test_each_class_cumul = trainer.evaluate(dataloader_test_cumul,
                                                                                     each_class=True,
                                                                                     entity_order=all_seen_entity_list,
                                                                                     is_plot_hist=False)


        logger.info("Accumulation: Test_f1=%.3f, Test_ma_f1=%.3f, Test_f1_each_class=%s" % (
            f1_test_cumul, ma_f1_test_cumul, str(f1_test_each_class_cumul)))
        logger.info("Finish testing the %d-th iter!" % (iteration + 1))

        trainer.refer_train_dataloader = deepcopy(dataloader_train)


if __name__ == "__main__":
    params = get_params()
    main_cl(params)


