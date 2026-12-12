"""USAD with a shared encoder, two decoders and a linear output for HAI z scores."""
import torch
from torch import nn
from torch.nn.functional import mse_loss


class USAD(nn.Module):
    def __init__(self, dimensions, widths, latent):
        super().__init__()
        a, b = widths
        self.encoder = nn.Sequential(nn.Linear(dimensions, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(),
                                     nn.Linear(b, latent), nn.ReLU())
        self.decoder_one = self.decoder(dimensions, a, b, latent)
        self.decoder_two = self.decoder(dimensions, a, b, latent)

    @staticmethod
    def decoder(dimensions, a, b, latent):
        return nn.Sequential(nn.Linear(latent,b), nn.ReLU(), nn.Linear(b,a), nn.ReLU(), nn.Linear(a,dimensions))

    def forward(self, w):
        encoded = self.encoder(w)
        w1 = self.decoder_one(encoded)
        w2 = self.decoder_two(encoded)
        w3 = self.decoder_two(self.encoder(w1))
        return w1, w2, w3

    def score(self, w, alpha, beta):
        w1 = self.decoder_one(self.encoder(w))
        w3 = self.decoder_two(self.encoder(w1))
        return alpha*(w-w1).square().mean(dim=-1) + beta*(w-w3).square().mean(dim=-1)

    def optimizers(self, rate):
        return tuple(torch.optim.Adam([*self.encoder.parameters(), *d.parameters()], lr=rate)
                     for d in (self.decoder_one, self.decoder_two))

    def train_batch(self, x, epoch, opt1, opt2):
        fraction = 1.0 / epoch
        self.zero_grad(set_to_none=True)
        w1 = self.decoder_one(self.encoder(x))
        w3 = self.decoder_two(self.encoder(w1))
        loss1 = fraction*mse_loss(x,w1) + (1-fraction)*mse_loss(x,w3)
        loss1.backward()
        opt1.step()
        self.zero_grad(set_to_none=True)
        _, w2, w3 = self(x)
        loss2 = fraction*mse_loss(x,w2) - (1-fraction)*mse_loss(x,w3)
        loss2.backward()
        opt2.step()
        return loss1.item(), loss2.item()


def windows(array, width, stride):
    """Causal trailing observed windows anchored to the frozen common targets."""
    return torch.as_tensor(array).unfold(0,width,1)[1::stride].transpose(-1,-2)
