import { ChangeDetectionStrategy, Component } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatCardModule } from '@angular/material/card';

@Component({
  selector: 'app-library-page',
  imports: [MatButtonModule, MatCardModule],
  template: `
    <section class="page-heading">
      <p class="eyebrow">Evidence library</p>
      <h1>Your regulatory documents, locally indexed.</h1>
      <p class="lede">Add PDFs here to build a private, traceable evidence base.</p>
    </section>

    <mat-card appearance="outlined">
      <mat-card-content>
        <span class="empty-mark" aria-hidden="true">PDF</span>
        <h2>No documents yet</h2>
        <p>PDF upload and indexing arrive in the next vertical slice.</p>
        <button mat-flat-button disabled>Add documents</button>
      </mat-card-content>
    </mat-card>
  `,
  styleUrl: './page.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class LibraryPage {}
