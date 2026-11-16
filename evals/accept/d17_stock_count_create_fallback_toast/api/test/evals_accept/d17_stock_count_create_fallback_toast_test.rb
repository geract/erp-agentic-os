# frozen_string_literal: true

require "test_helper"

class D17StockCountCreateFallbackToastTest < ActionDispatch::IntegrationTest
  HOST = { "Host" => "testorg.example.com" }.freeze

  setup do
    @org = isolate_organization(create(:organization, slug: "testorg"))
    sign_in_as(create(:user, :super_admin, organization: @org, password: "password123"))
    @branch = create(:branch, organization: @org)
    category = create(:product_category, organization: @org)
    product = create(:product, organization: @org, product_category: category)
    @variant = create(:product_variant, organization: @org, product: product)
    BranchStock.create!(organization: @org, branch: @branch, product_variant: @variant, stock: 7)
  end

  test "creating a count with lines from stock answers 201 with one line per stocked variant" do
    post api_v1_stock_counts_url, params: { stock_count: { branch_id: @branch.id }, generate_lines: true }, headers: HOST

    assert_response :created
    count = StockCount.find(JSON.parse(response.body)["data"]["id"])
    assert_equal [ [ @variant.id, 7 ] ], count.stock_count_lines.pluck(:product_variant_id, :system_quantity)
  end
end
