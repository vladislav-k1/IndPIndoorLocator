import numpy as np
from BaseModel import BaseModel
from network_c2de import *

class cd2eFinalModel(BaseModel):
    """ This class implements the model described in the paper Coming Down to Earth
    https://openaccess.thecvf.com/content/CVPR2021/papers/Toker_Coming_Down_to_Earth_Satellite-to-Street_View_Synthesis_for_Geo-Localization_CVPR_2021_paper.pdf

    The code is based on the author's provided code in
    https://github.com/aysim/comingdowntoearth

    """

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

        """
        # changing the default values
        parser.set_defaults(dataset_mode='street2vec',
                            polar=True,
                            embedding_dim=2048,
                            num_augmentations=1)

        # New arguments
        # parser.add_argument('--rgan_checkpoint', type=str, default=None)
        parser.add_argument('--g_model', type=str, default='unet-skip')
        parser.add_argument('--d_model', type=str, default='basic')
        parser.add_argument('--r_model', type=str, default='SAFA')
        parser.add_argument('--sa_num', type=int, default=8)
        parser.add_argument('--channel_num', type=int, default=256)
        parser.add_argument("--input_c", type=int, default=3)  # Number of channels in Generator's input
        parser.add_argument("--segout_c", type=int, default=3)
        parser.add_argument("--realout_c", type=int, default=3)
        parser.add_argument("--n_layers", type=int, default=3)
        parser.add_argument("--feature_c", type=int, default=64)
        parser.add_argument("--condition", type=int, default=1)

        if is_train:
            parser.set_defaults(n_epochs=200,
                                n_epochs_decay=0,
                                batch_size=32,
                                print_freq=20,
                                display_freq=40,
                                save_latest_freq=10000,
                                save_epoch_freq=1
                                )
            parser.add_argument("--lr_g", type=float, default=0.0001, help="adam: learning rate")
            parser.add_argument("--lr_d", type=float, default=0.0001, help="adam: learning rate")
            parser.add_argument("--lr_r", type=float, default=0.0001, help="adam: learning rate")
            parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
            parser.add_argument("--b2", type=float, default=0.999,
                                help="adam: decay of first order momentum of gradient")

            # Loss parameters
            parser.add_argument("--lambda_gp", type=int, default=10, help="loss weight for gradient penalty")
            parser.add_argument("--lambda_l1", type=int, default=100, help="loss weight for l1")
            parser.add_argument("--lambda_ret1", type=int, default=1000, help="loss weight for retrieval")
            parser.add_argument("--lambda_sm", type=int, default=10, help="loss weight for soft margin")
            parser.add_argument("--hard_topk_ratio", type=float, default=1.0, help="hard negative ratio")
            parser.add_argument("--hard_decay1_topk_ratio", type=float, default=0.1, help="hard negative ratio")
            parser.add_argument("--hard_decay2_topk_ratio", type=float, default=0.05, help="hard negative ratio")
            parser.add_argument("--hard_decay3_topk_ratio", type=float, default=0.01, help="hard negative ratio")

            parser.add_argument("--n_critic", type=int, default=1,
                                help="number of training steps for discriminator per iter")

            parser.add_argument('--gan_loss', type=str, default='vanilla')

            parser.add_argument("--lambda", type=int, default=10)

        return parser

    def __init__(self, opt):
        """Initialize the class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)

        self.loss_names = ['r']

        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>

        if opt.input_c == 3 or opt.input_c == 1:
            self.visual_names = ['map', 'pano']
        elif opt.input_c == 6:
            self.visual_names = ['render', 'maptile', 'pano']
        else:
            raise Exception("Only 3 or 6 channels are supported")

        # Define networks
        self.netR = define_R(ret_method=opt.r_model, polar=opt.polar, gpu_ids=opt.gpu_ids, sa_num=opt.sa_num,
                             channel_num=opt.channel_num)

        # Optimizers
        if self.isTrain:  # during trainning
            self.model_names = ['R']  # specify the models you want to save to the disk
            self.optimizer_names = ['R']
            self.optimizer_R = torch.optim.Adam(self.netR.parameters(), lr=opt.lr_r, betas=(opt.b1, opt.b2))
            self.optimizers = [self.optimizer_R]

        else:
            self.model_names = ['R']

        self.batch_size = opt.batch_size
        self.ret_best_acc = 0.0
        self.iters = 0

    def set_input(self, sample):
        """Unpack sample data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            sample (dict): include the data itself and its metadata information.
        """
        map_ims = sample['X']
        pano_ims = sample['Y']
        self.image_paths = sample['paths']
        self.map = map_ims.to(self.device)
        self.pano = pano_ims.to(self.device)

        if self.opt.input_c == 6:
            self.render = self.map[:, :3, :, :]
            self.maptile = self.map[:, 3:6, :, :]

    def forward(self):
        self.X_o, self.Y_o = self.netR(self.pano, self.map)

    def backward_R(self, epoch):
        if epoch <= 20:
            self.loss_r = self.soft_margin_triplet_loss(self.X_o, self.Y_o, loss_weight=self.opt.lambda_sm,
                                                        hard_topk_ratio=self.opt.hard_topk_ratio)
        elif epoch > 20 and epoch <= 40:
            self.loss_r = self.soft_margin_triplet_loss(self.X_o, self.Y_o, loss_weight=self.opt.lambda_sm,
                                                        hard_topk_ratio=self.opt.hard_decay1_topk_ratio)
        elif epoch > 40 and epoch <= 60:
            self.loss_r = self.soft_margin_triplet_loss(self.X_o, self.Y_o, loss_weight=self.opt.lambda_sm,
                                                        hard_topk_ratio=self.opt.hard_decay2_topk_ratio)
        elif epoch > 60:
            self.loss_r = self.soft_margin_triplet_loss(self.X_o, self.Y_o, loss_weight=self.opt.lambda_sm,
                                                        hard_topk_ratio=self.opt.hard_decay3_topk_ratio)
        self.loss_r.backward()

    def optimize_parameters(self, epoch):
        self.forward()
        self.optimizer_R.zero_grad()
        self.backward_R(epoch)
        self.optimizer_R.step()

    def mutual_topk_acc(self, dists, topk=1):
        pos_dists = torch.diag(dists)
        N = len(pos_dists)
        # Distances smaller than positive pair
        dist_s2p = pos_dists.unsqueeze(1) - dists
        dist_p2s = pos_dists - dists

        acc_s2p = 100.0 * ((dist_s2p > 0).sum(1) < topk).sum().float() / N
        acc_p2s = 100.0 * ((dist_p2s > 0).sum(0) < topk).sum().float() / N
        return acc_p2s.item(), acc_s2p.item()

    def soft_margin_triplet_loss(self, sate_vecs, pano_vecs, loss_weight=10, hard_topk_ratio=1.0):
        dists = 2 - 2 * torch.matmul(sate_vecs, pano_vecs.permute(1, 0))  # Pairwise matches within batch
        pos_dists = torch.diag(dists)
        N = len(pos_dists)
        diag_ids = np.arange(N)
        num_hard_triplets = int(hard_topk_ratio * (N * (N - 1))) if hard_topk_ratio < 1.0 else N * (N - 1)

        # Match from map to street pano
        triplet_dist_s2p = pos_dists.unsqueeze(1) - dists
        loss_s2p = torch.log(1 + torch.exp(loss_weight * triplet_dist_s2p))
        loss_s2p[diag_ids, diag_ids] = 0  # Ignore diagnal losses

        if hard_topk_ratio < 1.0:  # Hard negative mining
            loss_s2p = loss_s2p.view(-1)
            loss_s2p, s2p_ids = torch.topk(loss_s2p, num_hard_triplets)
        loss_s2p = loss_s2p.sum() / num_hard_triplets

        # Match from street pano to map
        triplet_dist_p2s = pos_dists - dists
        loss_p2s = torch.log(1 + torch.exp(loss_weight * triplet_dist_p2s))
        loss_p2s[diag_ids, diag_ids] = 0  # Ignore diagnal losses

        if hard_topk_ratio < 1.0:  # Hard negative mining
            loss_p2s = loss_p2s.view(-1)
            loss_p2s, p2s_ids = torch.topk(loss_p2s, num_hard_triplets)
        loss_p2s = loss_p2s.sum() / num_hard_triplets
        # Total loss
        loss = (loss_s2p + loss_p2s) / 2.0
        return loss

    def compute_visuals(self, writer, iters):
        visuals = self.get_current_visuals()
        mean = torch.Tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(self.device)
        std = torch.Tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(self.device)

        for key, visual in visuals.items():
            v = visual * std + mean
            writer.add_image(key, v[0], global_step=iters)




