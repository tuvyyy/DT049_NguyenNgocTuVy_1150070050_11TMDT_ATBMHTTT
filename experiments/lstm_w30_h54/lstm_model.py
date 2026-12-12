"""One-step multivariate LSTM used by the isolated DT049 experiment."""

from torch import nn


class OneStepLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=79,
            hidden_size=54,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
            bidirectional=False,
        )
        self.fc = nn.Linear(54, 79)

    def forward(self, windows):
        _, (hidden, _) = self.lstm(windows)
        return self.fc(hidden[-1])

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

