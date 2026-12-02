import pickle
from pathlib import Path
import argparse
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import os
from torch.utils.data import WeightedRandomSampler
import matplotlib.pyplot as plt
import random
from common import (DATASET_DIR, MODEL_DIR, vocab_letters, MODEL_PARAM_KEYS, CLS_TOKEN, PAD_TOKEN, MASK_TOKEN,
                    BOS_TOKEN, EOS_TOKEN, TOKENIZATIONS, ARCHS, NOTATIONS, DEFAULT_NOTATION, tokenize, build_vocab,
                    special_tokens, formula_string)

number_pl = None
arch = "bert"  # "bert": masked LM, bidirectional attention; "gpt": next-token LM, causal attention; "electra":
# replaced-token detection (a discriminator, bidirectional attention, trained with a small masked-LM generator)
notation = "infix"  # how formulas are written (see common.NOTATIONS); set from --notation in main()
cls = None
letters = []
vocab = []
idx_t = []
tok_to_id = {}
max_len = None
vocab_size = None
pad_id = None
mask_id = None
optimizer = None
loss_fn = None
hidden = None
device = None
model = None
dataset = None
dataloader = None
dev_dataset = None
dev_dataloader = None
generator = None  # ELECTRA: the generator (the discriminator is `model`)
gen_hidden = None  # ELECTRA: hidden size of the generator
disc_weight = None  # ELECTRA: weight of the discriminator loss
dev_details = {}  # ELECTRA: the generator and discriminator dev losses of the last eval_loss
history = []
best_dev_loss = None
best_epoch = None

# label of the positions ignored by the loss (BERT: not masked, padding, [CLS]; GPT: padding); PyTorch's conventional value
IGNORE_INDEX = -100

DEFAULT_LR = 3e-3  # learning rate of AdamW (--lr)
DEFAULT_MLM_PROB = 0.15  # probability for each (non-padding, non-[CLS]) token to be masked (--mlm_prob)
DEFAULT_DISC_WEIGHT = 50.0  # ELECTRA: weight of the discriminator loss (--disc_weight), as in Clark et al. (2020)
mlm_prob = DEFAULT_MLM_PROB  # set from --mlm_prob in main()

def formula_text(i, t=True):
    # the string, in the model's notation, of the true (t) or false formula of index i
    return formula_string(tfg.true_le(i) if t else tfg.false_le(i), notation)

def encode(i, max_len, t=True):
    formula = formula_text(i, t)
    ids = [tok_to_id[tok] for tok in tokenize(formula, tokenization)]
    if arch == "gpt":
        ids = [tok_to_id[BOS_TOKEN]] + ids + [tok_to_id[EOS_TOKEN]]
    elif cls:
        ids = [tok_to_id[CLS_TOKEN]] + ids
    real_len = len(ids)
    ids += [tok_to_id[PAD_TOKEN]] * (max_len - real_len)
    mask = [1]*real_len + [0]*(max_len - real_len)
    return ids, mask

def seq_len(s):
    return len(tokenize(s, tokenization))

# model
class EncoderTransformer(nn.Module):
  # The language model (for ELECTRA: the discriminator, whose head gives at each position the logit of "this token
  # was replaced"). hidden_size, out_size: for the ELECTRA generator (default: those of the model).
  def __init__(self, hidden_size=None, out_size=None):
    super().__init__()
    h = hidden if hidden_size is None else hidden_size
    if out_size is None:
        out_size = 1 if arch == "electra" else vocab_size
    self.tok_emb = nn.Embedding(vocab_size, h, padding_idx=pad_id)
    self.pos_emb = nn.Embedding(max_len, h)
    encoder_layer = nn.TransformerEncoderLayer(d_model=h, nhead=heads, dim_feedforward=h*4,batch_first=True)
    self.encoder = nn.TransformerEncoder(encoder_layer,num_layers=layers)
    self.mlm_head = nn.Linear(h, out_size)  # (for GPT-style models: predicts the next token)
    self.causal = (arch == "gpt")  # (not a parameter: the checkpoints of both architectures have the same structure)

  def forward(self, input_ids, attention_mask):
    B,T= input_ids.shape
    positions = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
    x = self.tok_emb(input_ids) + self.pos_emb(positions)
    pad_mask = (attention_mask == 0)  # True = ignore this position
    if self.causal:
        # True = position j cannot be attended to from position i < j (every position sees at least [BOS])
        causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=input_ids.device), diagonal=1)
        hidden = self.encoder(x, mask=causal_mask, src_key_padding_mask=pad_mask, is_causal=True)
    else:
        hidden = self.encoder(x, src_key_padding_mask=pad_mask)
    logits = self.mlm_head(hidden)
    return hidden, logits    

def mask_tokens(input_ids, attention_mask):
    labels = input_ids.clone()
    prob = torch.full(input_ids.shape, mlm_prob, device=input_ids.device)
    prob[attention_mask == 0] = 0.0
    if cls:
        prob[:, 0] = 0.0   # never mask [CLS]
    mask = torch.bernoulli(prob).bool()
    labels[~mask] = IGNORE_INDEX
    masked_input = input_ids.clone()
    masked_input[mask] = mask_id
    return masked_input, labels

def next_token_labels(input_ids, attention_mask):
    # labels of a GPT-style model: the label at position t is the token at position t+1 (ignored for padding)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    following = input_ids[:, 1:].clone()
    following[attention_mask[:, 1:] == 0] = IGNORE_INDEX
    labels[:, :-1] = following
    return labels

def inputs_and_labels(input_ids, attention_mask):
    # the input of the model and the labels of its outputs, for the architecture's training objective
    if arch == "gpt":
        return input_ids, next_token_labels(input_ids, attention_mask)
    return mask_tokens(input_ids, attention_mask)

def electra_losses(input_ids, attention_mask, masked_input, labels, rng=None):
    # ELECTRA (Clark et al., 2020): the generator, a small masked LM, predicts the masked tokens; each one is replaced
    # by a token sampled from its prediction (special tokens excluded); the discriminator (`model`) then predicts,
    # for each token of the formula (not padding nor [CLS]), whether it was replaced (a sampled token identical to
    # the original one counts as original). No gradient flows from the discriminator to the generator through the
    # sampling. Returns (generator loss, discriminator loss).
    # rng: a torch.Generator for the sampling (default: the global one)
    _, gen_logits = generator(masked_input, attention_mask)
    gen_loss = loss_fn(gen_logits.view(-1, vocab_size), labels.view(-1))
    masked = labels != IGNORE_INDEX
    with torch.no_grad():
        logits = gen_logits[masked].float()
        logits[:, [tok_to_id[t] for t in (PAD_TOKEN, MASK_TOKEN, CLS_TOKEN) if t in tok_to_id]] = float("-inf")
        sampled = torch.multinomial(torch.softmax(logits, -1), 1, generator=rng).squeeze(-1)
        corrupted = input_ids.clone()
        corrupted[masked] = sampled
        replaced = (corrupted != input_ids).float()
        judged = attention_mask.bool()
        if cls:
            judged[:, 0] = False
    _, disc_logits = model(corrupted, attention_mask)
    disc_loss = nn.functional.binary_cross_entropy_with_logits(disc_logits.squeeze(-1)[judged], replaced[judged])
    return gen_loss, disc_loss

def train_step(input_ids, attention_mask):
    masked_input, labels = inputs_and_labels(input_ids, attention_mask)
    if not (labels != IGNORE_INDEX).any():
        # no token was masked (unlikely, but possible for a small batch of short formulas, e.g. the last
        # batch of an epoch): the mean cross-entropy would be 0/0 = NaN (with zero gradients), which would
        # make the epoch's train loss NaN, so skip this batch
        # (in eval_loss, a NaN dev loss would also count as "no improvement", halving the lr)
        return None
    if arch == "electra":
        gen_loss, disc_loss = electra_losses(input_ids, attention_mask, masked_input, labels)
        loss = gen_loss + disc_weight * disc_loss
    else:
        _, logits = model(masked_input, attention_mask)
        loss = loss_fn(logits.view(-1, vocab_size), labels.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

class FormulaDataset(torch.utils.data.Dataset):
    def __init__(self, idx_list, max_len, t=True):
        self.idx_list = idx_list
        self.max_len = max_len
        self.t = t

    def __len__(self):
        return len(self.idx_list)

    # encoding during training
    def __getitem__(self,idx):
        ids, mask = encode(self.idx_list[idx], self.max_len, self.t)
        return torch.tensor(ids), torch.tensor(mask), idx

# training
def eval_loss(dataloader, seed=0):
    # mean loss over the batches (masked input, labels, attention mask) of `dataloader`; ELECTRA: batches (input,
    # masked input, labels, attention mask), loss = generator loss + disc_weight * discriminator loss, with the
    # sampling of the replacements seeded with `seed` (the components are stored in dev_details)
    if arch == "electra":
        return electra_eval_loss(dataloader, seed)
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch_masked_input, batch_labels, batch_attention_mask in dataloader:
            if not (batch_labels != IGNORE_INDEX).any():
                continue  # nothing to predict in this batch (its loss would be NaN)
            batch_masked_input = batch_masked_input.to(device)
            batch_labels = batch_labels.to(device)
            batch_attention_mask = batch_attention_mask.to(device)
            _, logits = model(batch_masked_input, batch_attention_mask)
            loss = loss_fn(logits.view(-1, vocab_size), batch_labels.view(-1))
            total_loss += loss.item()
            n_batches += 1
    model.train()
    return total_loss / n_batches


def electra_eval_loss(dataloader, seed):
    model.eval()
    generator.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    gen_total = disc_total = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch_input_ids, batch_masked_input, batch_labels, batch_attention_mask in dataloader:
            if not (batch_labels != IGNORE_INDEX).any():
                continue
            gen_loss, disc_loss = electra_losses(batch_input_ids.to(device), batch_attention_mask.to(device),
                                                 batch_masked_input.to(device), batch_labels.to(device), rng)
            gen_total += gen_loss.item()
            disc_total += disc_loss.item()
            n_batches += 1
    model.train()
    generator.train()
    dev_details.clear()
    dev_details.update(gen=gen_total / n_batches, disc=disc_total / n_batches)
    return (gen_total + disc_weight * disc_total) / n_batches


def main():
    print("starting")
    parser = argparse.ArgumentParser()
    parser.add_argument("--logic", choices=["pl","fol"], default="pl",
                    help="choose logic: pl or fol")
    parser.add_argument("--dataset_folder", type=str, required=True, help="name of the folder where the dataset that'll be used for training is stored")
    parser.add_argument("--cls", action="store_true", help="add [CLS] on tokenization")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--r_bias", action="store_true", help="add reporting bias to the creation of the batches")
    parser.add_argument("--bias_power", type=float, default=1.0, help="exponent applied to prob() before it's used as a sampling weight (only when --r_bias is set); >1 sharpens the contrast between high- and low-informativity formulas, 1.0 = original behavior")
    parser.add_argument("--seed", type=int, default=0, help="seed for model init and sampling")
    parser.add_argument("--patience", type=int, default=5, help="stop after this many consecutive epochs with no dev loss improvement; halves lr on each bad epoch")
    parser.add_argument("--tokenization", choices=TOKENIZATIONS, default="char") 
    parser.add_argument("--arch", choices=ARCHS, default="bert", help="bert: masked LM with bidirectional attention; gpt: next-token LM with causal attention; electra: replaced-token detection, with a learned generator")
    parser.add_argument("--notation", choices=NOTATIONS, default=DEFAULT_NOTATION,
                        help="polish: prefix notation without brackets nor commas, e.g. ∃a∧Aa¬Bab; "
                             "infix: fully bracketed, e.g. (∃a(A(a)∧(¬B(a,b))))")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="initial learning rate of AdamW (halved on each epoch without dev loss improvement)")
    parser.add_argument("--mlm_prob", type=float, default=DEFAULT_MLM_PROB, help="probability for each token to be masked")
    parser.add_argument("--gen_hidden", type=int, default=None,
                        help="electra: hidden size of the generator (default: hidden // 2); same number of layers and "
                             "heads as the discriminator")
    parser.add_argument("--disc_weight", type=float, default=DEFAULT_DISC_WEIGHT,
                        help="electra: weight of the discriminator loss (the generator loss has weight 1)")
    args = parser.parse_args()
    if not args.lr > 0:
        parser.error("--lr must be positive")
    if not 0 < args.mlm_prob <= 1:
        parser.error("--mlm_prob must be in (0, 1]")
    if args.arch == "gpt" and args.cls:
        parser.error("--cls is not supported with --arch gpt ([CLS] would only see itself; use the last position)")
    if args.arch == "gpt" and args.mlm_prob != DEFAULT_MLM_PROB:
        parser.error("--mlm_prob does not apply to --arch gpt (no masking)")
    if args.arch != "electra" and (args.gen_hidden is not None or args.disc_weight != DEFAULT_DISC_WEIGHT):
        parser.error("--gen_hidden and --disc_weight only apply to --arch electra")
    if args.arch == "electra":
        if args.gen_hidden is None:
            args.gen_hidden = args.hidden // 2
        if args.gen_hidden <= 0 or args.gen_hidden % args.heads:
            parser.error("--gen_hidden must be a positive multiple of --heads")

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    global hidden, heads, layers, idx_t, dev_t, number_pl, cls, max_len, vocab, letters, tok_to_id, vocab_size, pad_id, mask_id, tokenization, tfg, mlm_prob, arch, notation
    global generator, gen_hidden, disc_weight

    folder = DATASET_DIR / args.dataset_folder

    cls = args.cls
    arch = args.arch
    notation = args.notation
    mlm_prob = args.mlm_prob
    tokenization = args.tokenization
    batch_size = args.batch_size
    epochs = args.epochs
    hidden = args.hidden
    heads = args.heads
    layers = args.layers
    gen_hidden = args.gen_hidden
    disc_weight = args.disc_weight

    # Import the right generator module based on logic
    logic = args.logic
    if logic == 'pl':
        import tf_generation as tfg
    else:
        import tf_generation_fol as tfg
        from classes_fol import P   # needed to rebuild predicate objects

    # load the parameters the corpus was generated with
    act_world = pickle.load(open(folder / "act_world.pkl", "rb"))
    alt_worlds = pickle.load(open(folder / "alt_worlds.pkl", "rb"))
    params = pickle.load(open(folder / "params.pkl", "rb"))

    # Handle parameter loading for PL vs FOL
    if logic == 'pl':
        number_pl, min_depth, max_depth, corpus_size, prop_td, n_worlds = params
        # PL setup
        tfg.setup(number_pl_=number_pl, max_depth_=max_depth, 
                  act_world_=act_world, alt_worlds_=alt_worlds)
        # Build alphabet for PL
        letters = vocab_letters("pl", number_pl=number_pl)
    else:
        # FOL: params is a dictionary
        domain = params['domain']
        variables = params['variables']
        predicates_info = params['predicates']   # list of (name, arity)
        min_arity = params['min_arity']
        max_arity = params['max_arity']
        min_depth = params['min_depth']
        max_depth = params['max_depth']
        corpus_size = params['corpus_size']
        n_worlds = params['n_worlds']
        number_pr = params['number_pr']
        number_vr = params['number_vr']
        
        # Rebuild P objects (required for setup)
        predicates = [P(name, arity) for name, arity in predicates_info]
        
        # FOL setup
        tfg.setup(domain_=domain, variables_=variables, predicates_=predicates,
                  min_arity_=min_arity, max_arity_=max_arity,
                  min_depth_=min_depth, max_depth_=max_depth,
                  act_world_=act_world, alt_worlds_=alt_worlds)
        
        # Build alphabet for FOL
        letters = vocab_letters("fol", number_pr=number_pr, number_vr=number_vr)
        
        # We don't need number_pl for FOL, but keep it as None for compatibility
        number_pl = None

    # load the actual corpus
    idx_t = pickle.load(open(folder / "train.pkl", "rb"))
    dev_t = pickle.load(open(folder / "dev_t.pkl", "rb"))
    dev_f = pickle.load(open(folder / "dev_f.pkl", "rb"))

    # build the vocabulary (using the appropriate alphabet)
    vocab = build_vocab(logic, cls, tokenization, letters, arch=arch, notation=notation)

    tok_to_id = {tok: i for i, tok in enumerate(vocab)}
    
    # Compute max_len (for FOL we need to handle the string conversion appropriately)
    # (for FOL, true_le and false_le are both form_le)
    max_len = max(max(seq_len(formula_text(i)) for i in idx_t),
                  max(seq_len(formula_text(i)) for i in dev_t),
                  max(seq_len(formula_text(i, t=False)) for i in dev_f))
    
    max_len += len(special_tokens(arch, cls))
    vocab_size = len(vocab)
    pad_id = tok_to_id[PAD_TOKEN]
    mask_id = tok_to_id.get(MASK_TOKEN)  # (None for GPT-style models)

    # create model, optimizer and loss function
    global model, optimizer, loss_fn, dataloader, device, dataset, dev_dataset, dev_dataloader
    model = EncoderTransformer()
    trained = list(model.parameters())
    if arch == "electra":
        generator = EncoderTransformer(hidden_size=gen_hidden, out_size=vocab_size)
        trained += list(generator.parameters())
    optimizer = torch.optim.AdamW(trained, lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    dataset = FormulaDataset(idx_t, max_len)

    # training
    if args.r_bias:
        probs = pickle.load(open(folder / "probs.pkl", "rb"))
        probs_t = torch.tensor(probs, dtype=torch.float) ** args.bias_power
    else:
        probs_t = torch.ones(len(dataset)) #if flag --bias is not activated, the random sampling happens uniformly 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.5, device=0)

    model = model.to(device)
    if generator is not None:
        generator = generator.to(device)

    sampler = WeightedRandomSampler(weights=probs_t, num_samples=len(dataset), replacement=True)
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler)

    dev_dataset = FormulaDataset(dev_t, max_len)
    dev_dataloader_raw = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False)

    # freeze dev masking pattern once, same for every run/epoch (GPT-style: deterministic next-token labels)
    torch.manual_seed(args.seed)  # reuse the same fixed seed so both conditions see identical dev masking
    fixed_dev_batches = []
    with torch.no_grad():
        for batch_input_ids, batch_attention_mask, _ in dev_dataloader_raw:
            masked_input, labels = inputs_and_labels(batch_input_ids, batch_attention_mask)
            if arch == "electra":
                fixed_dev_batches.append((batch_input_ids, masked_input, labels, batch_attention_mask))
            else:
                fixed_dev_batches.append((masked_input, labels, batch_attention_mask))

    # wrap it as something eval_loss can iterate the same way every time
    dev_dataloader = fixed_dev_batches
    
    # folders to save the checkpoints
    suffix = ""
    if args.arch == "gpt":
        suffix += "_gpt"
    if args.arch == "electra":
        suffix += "_electra"
        if args.gen_hidden != args.hidden // 2:
            suffix += f"_gh{args.gen_hidden}"
        if args.disc_weight != DEFAULT_DISC_WEIGHT:
            suffix += f"_dw{args.disc_weight:g}"
    if notation == "polish":
        # (the notation of the models trained before Polish notation became the default is infix; the folders of
        # Polish-notation models are marked, so that they cannot overwrite these models)
        suffix += "_polish"
    if args.cls:
        suffix += "_cls"
    if args.r_bias:
        suffix += "_rb"
        if args.bias_power != 1.0:
            suffix += f"_bp{args.bias_power:g}"
    # non-default values only, so that the folders of the models trained with the defaults keep their names
    # (otherwise, runs only differing by these values would overwrite each other)
    if args.lr != DEFAULT_LR:
        suffix += f"_lr{args.lr:g}"
    if args.mlm_prob != DEFAULT_MLM_PROB:
        suffix += f"_mlm{args.mlm_prob:g}"
    if tokenization == "bigram":
        suffix += "_bigram"
    elif tokenization == "bigram2":
        suffix += "_bigram2"
    # Add logic to suffix
    suffix += f"_{logic}"

    out_dir = (MODEL_DIR/ f"{args.batch_size}bs_{args.epochs}e_{args.hidden}hl_{args.heads}h_{args.layers}l{suffix}_seed{args.seed}_{args.dataset_folder}")
    out_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_dev_loss = float("inf")
    best_epoch = None
    bad_epochs = 0

    seen = set()
    total_seen = 0

    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0
        for batch_input_ids, batch_attention_mask, batch_idx in dataloader:
            total_seen += len(batch_idx)  # (do not overwrite `batch_size`: it is saved in params.pkl below)
            seen.update(batch_idx.tolist())

            batch_input_ids = batch_input_ids.to(device)
            batch_attention_mask = batch_attention_mask.to(device)
            loss = train_step(batch_input_ids, batch_attention_mask)
            if loss is None:
                continue
            total_loss += loss
            n_batches += 1
        train_loss = total_loss / n_batches
        dev_loss = eval_loss(dev_dataloader, args.seed)
        history.append((epoch, train_loss, dev_loss))
        details = (f"  (generator {dev_details['gen']:.4f}, discriminator {dev_details['disc']:.4f})"
                   if arch == "electra" else "")
        print(f"epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  dev_loss={dev_loss:.4f}{details}")

        torch.save(model.state_dict(), out_dir / f"epoch_{epoch + 1}.pt")
        if generator is not None:  # (not matched by the "epoch_*.pt" pattern of the checkpoints of the model)
            torch.save(generator.state_dict(), out_dir / f"generator_epoch_{epoch + 1}.pt")

        if dev_loss < best_dev_loss - 1e-3:
            best_dev_loss = dev_loss
            best_epoch = epoch + 1
            bad_epochs = 0
        else:
            bad_epochs += 1
            for g in optimizer.param_groups:  # anneal lr, same pattern as probe.py
                g["lr"] *= 0.5
            if bad_epochs >= args.patience:
                print(f"no dev improvement for {args.patience} epochs, stopping at epoch {epoch + 1}")
                break

    print(f"best epoch: {best_epoch}  best_dev_loss: {best_dev_loss:.4f}")
    print(f"stopped at epoch: {epoch + 1}")
    print(f"Total examples seen: {total_seen}")
    print(f"Unique examples seen: {len(seen)}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Coverage: {100 * len(seen) / len(dataset):.2f}%")

    p_out = out_dir / "params.pkl"
    model_params = {"dataset_folder": args.dataset_folder, "cls": cls, "batch_size": batch_size, "epochs": epochs,
                    "hidden": hidden, "heads": heads, "layers": layers, "r_bias": args.r_bias,
                    "tokenization": tokenization, "logic": logic, "arch": arch,
                    "notation": notation,
                    "args": vars(args)}  # all the command-line arguments (seed, bias_power, ...)
    assert set(model_params) == set(MODEL_PARAM_KEYS) | {"args"}
    with open(p_out, "wb") as f:
        pickle.dump(model_params, f)

    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    # training history and best epoch (by dev loss), e.g. for `--epoch best` in plot_preds_fol.py
    with open(out_dir / "history.pkl", "wb") as f:
        pickle.dump({"history": history, "best_epoch": best_epoch, "best_dev_loss": best_dev_loss}, f)
        
    # plot losses
    epochs_plot = [h[0]+1 for h in history]
    train_losses = [h[1] for h in history]
    dev_losses = [h[2] for h in history]

    plt.figure(figsize=(10, 6))
    plt.plot(epochs_plot, train_losses, label='Train Loss')
    plt.plot(epochs_plot, dev_losses, label='Dev Loss')

    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Train and Dev Losses')
    plt.grid(True)
    plt.legend()

    plt.savefig(out_dir / "loss_plot.png")
    plt.show()

if __name__ == "__main__":
    main()