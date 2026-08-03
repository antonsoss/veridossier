import { ChangeDetectionStrategy, Component } from '@angular/core';
import { MatCardModule } from '@angular/material/card';

@Component({
  selector: 'app-ask-page',
  imports: [MatCardModule],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Grounded answers</p>
      <h1>Ask your evidence, not the internet.</h1>
      <p class="lede">Every answer will point back to the source PDF and page.</p>
    </section>

    <mat-card appearance="outlined">
      <mat-card-content>
        <span class="empty-mark" aria-hidden="true">?</span>
        <h2>Ask is ready for documents</h2>
        <p>Add and index a PDF before asking your first regulatory question.</p>
      </mat-card-content>
    </mat-card>
  `,
  styleUrl: './page.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class AskPage {}
