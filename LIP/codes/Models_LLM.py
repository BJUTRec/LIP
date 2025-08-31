# coding: utf-8

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from sklearn.cluster import KMeans
from utility.parser import parse_args
import math


args = parse_args()





class LGMRec(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, weight_size, dropout_list, image_feats, text_feats, inter_matrix, uu, ii, uu_norm,
                 ii_norm, num_layers, item_review_emb, user_review_feat, item_review_feat):
        super().__init__()
        self.v_feat = image_feats
        self.t_feat = text_feats

        self.embedding_dim = embedding_dim
        self.feat_embed_dim = embedding_dim

        self.n_personal_layer = 1
        self.n_common_layer = 1
        self.n_ui_layers = 3
        self.reg_weight = 0.000001
        self.alpha_1 = 0.3
        self.alpha_2 = 0.8  #best 0.8
        self.alpha_3 = 0.3
        self.alpha_4 = 0.8

        self.topk_uu = 10  #best 5
        self.topk_ii = 10

        self.keep_rate = 0.5
        self.alpha = 0.3
        self.cl_weight = 0.0001
        self.tau = 0.2
        self.ssm_reg = 0.04

        self.n_users = n_users
        self.n_items = n_items
        self.n_nodes = n_users + n_items



        # load dataset info
        self.interaction_matrix = inter_matrix.tocoo().astype(np.float32)
        self.ii = ii.tocoo().astype(np.float32)
        self.uu = uu.tocoo().astype(np.float32)
        self.ii_norm = ii_norm.tocoo().astype(np.float32)
        self.uu_norm = uu_norm.tocoo().astype(np.float32)

        self.adj = self.scipy_matrix_to_sparse_tenser(self.interaction_matrix, torch.Size((self.n_users, self.n_items)))
        self.popularity_adj_ii = self.scipy_matrix_to_sparse_tenser(self.ii, torch.Size((self.n_items, self.n_items)))
        self.popularity_adj_uu = self.scipy_matrix_to_sparse_tenser(self.uu, torch.Size((self.n_users, self.n_users)))
        self.popularity_adj_ii_norm = self.scipy_matrix_to_sparse_tenser(self.ii_norm, torch.Size((self.n_items, self.n_items)))
        self.popularity_adj_uu_norm = self.scipy_matrix_to_sparse_tenser(self.uu_norm, torch.Size((self.n_users, self.n_users)))

        self.num_inters, self.norm_adj = self.get_norm_adj_mat()
        self.num_inters = torch.FloatTensor(1.0 / (self.num_inters + 1e-7)).cuda()

        # init user and item ID embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        self.user_id_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_id_embedding.weight)

        self.drop = nn.Dropout(p=1 - self.keep_rate)

        # load item modal features

        self.image_embedding = nn.Embedding.from_pretrained(torch.Tensor(self.v_feat), freeze=True)
        self.text_embedding = nn.Embedding.from_pretrained(torch.Tensor(self.t_feat), freeze=True)


        '''
        mine
        '''
        self.text_u_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.image_u_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        nn.init.xavier_uniform_(self.text_u_embedding.weight)
        nn.init.xavier_uniform_(self.image_u_embedding.weight)
        self.num_layers = num_layers
        self.review_emb = item_review_emb
        self.review_embs_weight = nn.Embedding.from_pretrained(torch.Tensor(self.review_emb), freeze=True)
        self.k = 5
        self.intents = self.k_intent()
        self.intent_0_fc1 = nn.Linear(self.review_embs_weight.weight.shape[1], self.embedding_dim)
        self. text_intent = nn.Linear(self.embedding_dim, 1)
        self.image_intent = nn.Linear(self.embedding_dim, 1)


        
        # self.item_review_feat = item_review
        # self.text_review_weight = nn.Embedding.from_pretrained(torch.Tensor(self.item_review_feat), freeze=True)
        # adjacency_matrix = torch.zeros((self.n_users+self.n_items, self.n_users+self.n_items))
        # adjacency_matrix[:self.n_users, self.n_users:] = self.text_review_weight.weight
        # adjacency_matrix[self.n_users:, :self.n_users] = self.text_review_weight.weight.T
        # self.text_adjacency_matrix = adjacency_matrix.cuda()

        self.user_review_feat = user_review_feat
        self.user_review = nn.Embedding.from_pretrained(torch.Tensor(self.user_review_feat), freeze=True)
        self.item_review_feat = item_review_feat
        self.item_review = nn.Embedding.from_pretrained(torch.Tensor(self.item_review_feat), freeze=True)



        self.text_edge_weight = nn.Parameter(torch.FloatTensor(self.embedding_dim, self.embedding_dim)).cuda()
        self.image_edge_weight = nn.Parameter(torch.FloatTensor(self.embedding_dim, self.embedding_dim)).cuda()


        self.text_fc1 = nn.Linear(self.text_embedding.weight.shape[1], self.text_embedding.weight.shape[1])
        self.text_fc2 = nn.Linear(self.text_embedding.weight.shape[1], self.embedding_dim)
        self.image_fc1 = nn.Linear(self.image_embedding.weight.shape[1], self.image_embedding.weight.shape[1])
        self.image_fc2 = nn.Linear(self.image_embedding.weight.shape[1], self.embedding_dim)



        self.review_fc1 = nn.Linear(self.review_embs_weight.weight.shape[1], self.review_embs_weight.weight.shape[1])
        self.review_text = nn.Linear(self.review_embs_weight.weight.shape[1], self.embedding_dim)
        self.review_image = nn.Linear(self.review_embs_weight.weight.shape[1], self.embedding_dim)

        self.review_num = self.review_embs_weight.weight.shape[0]
        self.fusion_layer_text = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_layer_image = nn.Linear(self.embedding_dim, self.embedding_dim)


        self.fusion_intent_text_0 = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_intent_text_1 = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_intent_text_2 = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_intent_image_0 = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_intent_image_1 = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.fusion_intent_image_2 = nn.Linear(self.embedding_dim, self.embedding_dim)

        # self.user_review_f1 = nn.Linear(self.user_review.weight.shape[1], self.embedding_dim)
        # self.item_review_f1 = nn.Linear(self.item_review.weight.shape[1], self.embedding_dim)

        self.user_review_f1 = nn.Linear(self.user_review.weight.shape[1], self.user_review.weight.shape[1])
        self.item_review_f1 = nn.Linear(self.item_review.weight.shape[1], self.item_review.weight.shape[1])
        self.user_review_text = nn.Linear(self.user_review.weight.shape[1], self.embedding_dim)
        self.item_review_text = nn.Linear(self.item_review.weight.shape[1], self.embedding_dim)
        self.user_review_image = nn.Linear(self.user_review.weight.shape[1], self.embedding_dim)
        self.item_review_image = nn.Linear(self.item_review.weight.shape[1], self.embedding_dim)


        self.text_linear = nn.Linear(self.text_embedding.weight.shape[1], self.embedding_dim)
        self.image_linear = nn.Linear(self.text_embedding.weight.shape[1], self.embedding_dim)


        self.relu = nn.ReLU()


    def scipy_matrix_to_sparse_tenser(self, matrix, shape):
        row = matrix.row
        col = matrix.col
        i = torch.LongTensor(np.array([row, col]))
        data = torch.FloatTensor(matrix.data)
        return torch.sparse.FloatTensor(i, data, shape).cuda()

    def get_norm_adj_mat(self):
        A = sp.dok_matrix((self.n_nodes, self.n_nodes), dtype=np.float32)
        inter_M = self.interaction_matrix
        inter_M_t = self.interaction_matrix.transpose()
        data_dict = dict(zip(zip(inter_M.row, inter_M.col + self.n_users), [1] * inter_M.nnz))
        data_dict.update(dict(zip(zip(inter_M_t.row + self.n_users, inter_M_t.col), [1] * inter_M_t.nnz)))
        A._update(data_dict)
        # norm adj matrix
        sumArr = (A > 0).sum(axis=1)
        # add epsilon to avoid Devide by zero Warning
        diag = np.array(sumArr.flatten())[0] + 1e-7
        diag = np.power(diag, -0.5)
        D = sp.diags(diag)
        L = D * A * D
        # covert norm_adj matrix to tensor
        L = sp.coo_matrix(L)
        return sumArr, self.scipy_matrix_to_sparse_tenser(L, torch.Size((self.n_nodes, self.n_nodes)))


    def build_knn_neighbourhood(self, adj, topk):
        knn_val, knn_ind = torch.topk(adj, topk, dim=-1)
        weighted_adjacency_matrix = (torch.zeros_like(adj)).scatter_(-1, knn_ind, knn_val)
        return weighted_adjacency_matrix


    def compute_normalized_laplacian(self,adj):
        rowsum = torch.sum(adj, -1)
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = torch.diagflat(d_inv_sqrt)
        L_norm = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        return L_norm


    def build_sim(self, context):
        context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
        sim = torch.mm(context_norm, context_norm.transpose(1, 0))
        return sim


    def get_image_adjacency(self):
        image_adjacency = self.text_review_weight.weight
        out = self.review_fc(image_adjacency)
        # out = self.relu(out)
        adjacency_matrix = torch.zeros((self.n_users + self.n_items, self.n_users + self.n_items)).cuda()
        adjacency_matrix[:self.n_users, self.n_users:] = out
        adjacency_matrix[self.n_users:, :self.n_users] = out.T
        return adjacency_matrix




    def k_intent(self):
        review = self.review_embs_weight.weight
        review = review.cpu()
        review = review.numpy()
        kmeans = KMeans(n_clusters=self.k, random_state=0).fit(review)
        cluster_centers = kmeans.cluster_centers_
        intents = torch.tensor(cluster_centers).cuda()

        return intents

    def behavior_t(self, user_embs, item_embs, review_embeddings):
        ego_embeddings = torch.cat((user_embs, item_embs), dim=0)
        all_embeddings = []
        for layer_idx in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            combined_embeddings = torch.cat([ego_embeddings, review_embeddings], dim=0)
            combined_embeddings = self.fusion_layer_text(combined_embeddings)

            embeddings = combined_embeddings[:self.n_nodes]
            all_embeddings += [embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        final_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        return final_embeddings



    def behavior_i(self, user_embs, item_embs, review_embeddings):
        ego_embeddings = torch.cat((user_embs, item_embs), dim=0)

        all_embeddings = []
        for layer_idx in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            combined_embeddings = torch.cat([ego_embeddings, review_embeddings], dim=0)
            combined_embeddings = self.fusion_layer_image(combined_embeddings)
            embeddings = combined_embeddings[:self.n_nodes]

            all_embeddings += [embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        final_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        return final_embeddings



    def behavior_text_review(self,user_embs, item_embs, user_review, item_review):
        # user_embs = user_embs * user_review
        # item_embs = item_embs * item_review
        # ego_embeddings = torch.cat((user_embs, item_embs), dim=0)
        # cge_embs = []
        # for _ in range(self.n_ui_layers):
        #     ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
        #     cge_embs += [ego_embeddings]
        # cge_embs = torch.stack(cge_embs, dim=1)
        # cge_embs = cge_embs.mean(dim=1, keepdim=False)


        ego_embeddings = torch.cat((user_embs, item_embs), dim=0)
        review_embeddings = torch.cat((user_review, item_review), dim=0)
        cge_embs = []
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            # review_embeddings = torch.sparse.mm(self.norm_adj, review_embeddings)
            # cge_embs += [ego_embeddings + review_embeddings]
            ego_embeddings = ego_embeddings + review_embeddings
            cge_embs += [ego_embeddings]
        cge_embs = torch.stack(cge_embs, dim=1)
        cge_embs = cge_embs.mean(dim=1, keepdim=False)

        return cge_embs




    def behavior_image_review(self,user_embs, item_embs, user_review, item_review):

        ego_embeddings = torch.cat((user_embs, item_embs), dim=0)
        review_embeddings = torch.cat((user_review, item_review), dim=0)
        cge_embs = []
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            # review_embeddings = torch.sparse.mm(self.norm_adj, review_embeddings)
            # cge_embs += [ego_embeddings + review_embeddings]
            ego_embeddings = ego_embeddings + review_embeddings
            cge_embs += [ego_embeddings]
        cge_embs = torch.stack(cge_embs, dim=1)
        cge_embs = cge_embs.mean(dim=1, keepdim=False)

        return cge_embs


    def behavior(self, user, item):
        ego_embeddings = torch.cat((user, item), dim=0)
        cge_embs = []
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            cge_embs += [ego_embeddings]
        cge_embs = torch.stack(cge_embs, dim=1)
        cge_embs = cge_embs.mean(dim=1, keepdim=False)
        return cge_embs


    def intent_behavior(self, embeds):
        ego_embeddings = embeds
        cge_embs = []
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            cge_embs += [ego_embeddings]
        cge_embs = torch.stack(cge_embs, dim=1)
        cge_embs = cge_embs.mean(dim=1, keepdim=False)
        return cge_embs




    def forward(self):
        user_review = self.user_review.weight
        user_review = self.user_review_f1(user_review)
        item_review = self.item_review.weight
        item_review = self.item_review_f1(item_review)
        user_review_text = self.user_review_text(user_review)
        user_review_image = self.user_review_image(user_review)
        item_review_text = self.item_review_text(item_review)
        item_review_image = self.item_review_image(item_review)
        # review_ui = torch.cat((user_review, item_review), dim=0)



        # text
        # text_u_embs = self.user_id_embedding.weight
        text_u_embs = self.text_u_embedding.weight
        text_i_embs = self.text_embedding.weight
        text_i_embs = self.text_fc1(text_i_embs)
        text_i_embs = self.relu(text_i_embs)
        text_i_embs = self.text_fc2(text_i_embs)


        text_review = self.review_embs_weight.weight
        text_review = self.review_fc1(text_review) 
        review_t = self.review_text(text_review)
        review_i = self.review_image(text_review)
        # review_i = self.review_text(text_review)  

        # text_all_embs = self.behavior_text_review(text_u_embs, text_i_embs, user_review_text, item_review_text) 
        text_all_embs = self.behavior_text_review(text_u_embs, text_i_embs, user_review_image, item_review_image)
        # text_all_embs = torch.cat((text_u_embs, text_i_embs), dim=0)

        #image
        # image_u_embs = self.user_id_embedding.weight
        image_u_embs = self.image_u_embedding.weight
        image_i_embs = self.image_embedding.weight
        image_i_embs = self.image_fc1(image_i_embs)
        image_i_embs = self.relu(image_i_embs)
        image_i_embs = self.image_fc2(image_i_embs)


        # image_all_embs = self.image_behavior(image_u_embs, image_i_embs)
        # image_all_embs = self.behavior_i(image_u_embs, image_i_embs, review_i)
        image_all_embs = self.behavior_image_review(image_u_embs, image_i_embs, user_review_image, item_review_image)
        # image_all_embs = torch.cat((image_u_embs, image_i_embs), dim=0)


        #behavior
        user_id_embs = self.user_id_embedding.weight
        item_id_embs = self.item_id_embedding.weight
        behavior_embs = self.behavior(user_id_embs, item_id_embs)

        #
        intent = self.intents
        intent = self.intent_0_fc1(intent)
        intent_sum = 0
        for i in range(self.k):
            intent_i = intent[i]
            intent_sum = intent_sum + intent_i


        text_all_embs = text_all_embs + intent_sum
        image_all_embs = image_all_embs + intent_sum



        # no - intent
        last_text_u_embs, last_text_i_embs = torch.split(text_all_embs, [self.n_users, self.n_items], dim=0)
        last_image_u_embs, last_image_i_embs = torch.split(image_all_embs, [self.n_users, self.n_items], dim=0)
        last_embs = text_all_embs + image_all_embs + behavior_embs
        # last_embs = behavior_embs + image_all_embs
        u_embs, i_embs = torch.split(last_embs, [self.n_users, self.n_items], dim=0)
        self.behavior_embed = behavior_embs
        self.text_embed = text_all_embs
        self.image_embed = image_all_embs



        # intent prompt
        # intent_0 = torch.cat((self.user_intent_0.weight, self.item_intent_0.weight), dim=0)
        # intent_1 = torch.cat((self.user_intent_1.weight, self.item_intent_1.weight), dim=0)
        # intent_2 = torch.cat((self.user_intent_2.weight, self.item_intent_2.weight), dim=0)


        return u_embs, i_embs,[last_text_u_embs, last_text_i_embs],[last_image_u_embs, last_image_i_embs]



    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)
        bpr_loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        return bpr_loss

    def ssl_triple_loss(self, emb1, emb2, all_emb):
        norm_emb1 = F.normalize(emb1)
        norm_emb2 = F.normalize(emb2)
        norm_all_emb = F.normalize(all_emb)
        pos_score = torch.exp(torch.mul(norm_emb1, norm_emb2).sum(dim=1) / self.tau)
        ttl_score = torch.exp(torch.matmul(norm_emb1, norm_all_emb.T) / self.tau).sum(dim=1)
        ssl_loss = -torch.log(pos_score / ttl_score).sum()
        return self.cl_weight*ssl_loss

    def reg_loss(self, *embs):
        reg_loss = 0
        for emb in embs:
            reg_loss += torch.norm(emb, p=2)
        reg_loss /= embs[-1].shape[0]
        return self.reg_weight * reg_loss

    def ssm_loss(self, users, pos_items):
        pos_user_norm = F.normalize(users)
        pos_item_norm = F.normalize(pos_items)

        pos_score = torch.sum(pos_user_norm * pos_item_norm, dim=1)
        neg_score = torch.matmul(pos_user_norm, pos_item_norm.t())

        pos_score = torch.exp(pos_score / 0.2)
        neg_score = torch.sum(torch.exp(neg_score / 0.2), dim=1)

        ssm_loss = (-1) * torch.log(pos_score / neg_score)
        ssm_loss = torch.mean(ssm_loss)

        return 0.8 * self.ssm_reg * ssm_loss



    def ii_loss(self, pos_items, neg_items):
        pos_items_norm = F.normalize(pos_items)
        neg_items_norm = F.normalize(neg_items)
        positive_examples = pos_items_norm.view(-1, 10, 64)
        negative_examples = neg_items_norm.view(-1, 10, 64)

        ii_loss = 0.
        ii_loss_0 = 0.
        for i in range(positive_examples.shape[0]):
            pos_group = positive_examples[i]
            neg_group = negative_examples[i]

            pos_score = torch.matmul(pos_group, pos_group.t())
            neg_score = torch.matmul(pos_group, neg_group.t())

            pos_score = torch.sum(torch.exp(pos_score / 0.2), dim=1)
            neg_score = torch.sum(torch.exp(neg_score / 0.2), dim=1)
            loss = (-1) * torch.log(pos_score / neg_score)
            #loss = torch.log(pos_score / neg_score)
            ii_loss += torch.mean(loss)

        return ii_loss





    def get_embeddings(self):
        behavior_embs = self.behavior_embed
        text_all_embs = self.text_embed
        image_all_embs = self.image_embed

        user_id_embeddings, item_id_embeddings = torch.split(behavior_embs, [self.n_users, self.n_items])
        user_text_embeddings, item_text_embeddings = torch.split(text_all_embs, [self.n_users, self.n_items])
        user_image_embeddings, item_image_embeddings = torch.split(image_all_embs, [self.n_users, self.n_items])

        return user_id_embeddings, item_id_embeddings, user_text_embeddings, item_text_embeddings, user_image_embeddings, item_image_embeddings

